"""
dry_serial.py
Hardware-free stand-in for COMMAND.Command, used when "Dry run" is ticked.

DryCommand builds packets with the real Command.send_command() encoder, so
the encoding path is exercised exactly as on hardware, but writes them to a
fake port that decodes them the same way firmware main.py does and answers
like it (1 = ON, 2 = OFF, nothing for MOTOR, an encoder frame for READ,
0xFE = unknown). Nothing is sent anywhere. summary() reports what would have
been sent.

SIM is a simulated Pico that outlives single connections, like the real one:
it integrates the step rates it is sent into leg lengths and reports them
through simulated encoders with their own sign, lead and angle at home per
leg, so calibration has something real to find. For tests, SIM.stall[i] = True
makes leg i lose every step, SIM.slip[i] = 0.03 loses 3 % of them, and
SIM.reboot() forgets the turn counts.
"""

import random
import threading
import time

import numpy as np

from COMMAND import Command

STEP_CAP = 2 ** 14 - 1
FACTOR = 96.0                 # steps per mm, as in app.FACTOR


class SimPico:
    def __init__(self, seed=None):
        rng = random.Random(seed)
        self.sign = [rng.choice((1, -1)) for _ in range(6)]
        self.mm_per_rev = [400 / FACTOR * rng.uniform(0.99, 1.01) for _ in range(6)]  # 400 steps/turn
        self.phase = [rng.uniform(0, 4096) for _ in range(6)]
        self.legs = None                  # true leg lengths (mm)
        self.rate = np.zeros(6)           # steps/s being applied
        self.stall = [False] * 6
        self.slip = [0.0] * 6             # fraction of steps lost (0.03 = loses 3 %)
        self.mag_stat = [0x20] * 6        # AS5600 STATUS: 0x20 ok, 0x28 too strong, 0x30 weak, 0 none
        self.agc = [64] * 6
        self.perm = list(range(6))        # frame position s reports leg perm[s] (wiring order)
        self.t = None
        self.lock = threading.Lock()
        self.reboot()

    def ensure_legs(self, legs):
        """Where the simulated legs are the first time anything connects."""
        with self.lock:
            if self.legs is None:
                self.legs = np.array(legs, float)
                self._boot_base = None

    def advance(self):
        n = time.perf_counter()
        if self.t is not None and self.legs is not None:
            moving = np.array([0.0 if s else 1.0 - sl for s, sl in zip(self.stall, self.slip)])
            self.legs = self.legs + moving * self.rate / FACTOR * (n - self.t)
        self.t = n

    def _true_counts(self):
        return np.array([self.sign[i] * self.legs[i] * 4096 / self.mm_per_rev[i] + self.phase[i]
                         for i in range(6)])

    def reboot(self):
        with self.lock:
            self.session = random.getrandbits(20)
            self._boot_base = None        # counts restart from the angle
            self.rate = np.zeros(6)

    def counts(self):
        tc = self._true_counts()
        if self._boot_base is None:
            raw = np.mod(tc, 4096)
            self._boot_base = tc - raw
        c = [int(round(v)) for v in tc - self._boot_base]
        return [c[self.perm[s]] for s in range(6)]


SIM = SimPico()


def _diag_frame(sim):
    out = bytearray([0x21])
    for i in range(6):
        out += bytes([0x80 | sim.mag_stat[i], 0x80 | (sim.agc[i] >> 7), 0x80 | (sim.agc[i] & 0x7F), 0x80])
    out += bytes([0x80 | 0x3F, 0x80])
    out.append(0x80 | (sum(out) & 0x7F))
    return bytes(out)


def _frame(counts, session, status):
    out = bytearray([0x20])
    for v in list(counts) + [session]:
        v += 1 << 20
        out += bytes([0x80 | (v >> 14) & 0x7F, 0x80 | (v >> 7) & 0x7F, 0x80 | v & 0x7F])
    out.append(0x80 | (status & 0x7F))
    out.append(0x80 | (sum(out) & 0x7F))
    return bytes(out)


class _FakePort:
    """Just enough of a pyserial port for Command and the run loops."""

    def __init__(self, sim=SIM):
        self.sim = sim
        self.is_open = True
        self._replies = bytearray()
        self._rlock = threading.Lock()
        self.packets = 0
        self.motor_packets = 0
        self.max_sps = 0
        self.malformed = 0
        self.motor_while_off = 0
        self.enabled = False

    @property
    def in_waiting(self):
        if not self.is_open:
            raise OSError('dry-run port is closed')   # pyserial raises too
        return len(self._replies)

    def _reply(self, b):
        with self._rlock:
            self._replies.extend(b)

    def write(self, pkt):
        if not self.is_open:
            raise OSError('dry-run port is closed')
        pkt = bytes(pkt)
        self.packets += 1
        # Same framing rules the firmware relies on: 19 bytes, command byte
        # with the top bit clear, every parameter byte with it set.
        if len(pkt) != 19 or pkt[0] & 0x80 or any(not (b & 0x80) for b in pkt[1:]):
            self.malformed += 1
            self._reply(bytes([0xFE]))
            return len(pkt)
        cmd = pkt[0]
        sim = self.sim
        with sim.lock:
            sim.advance()
            if cmd in (0x10, 0x11):
                self.enabled = cmd == 0x10
                sim.rate[:] = 0
                self._reply(bytes([1 if cmd == 0x10 else 2]))
            elif cmd == 0x12:
                self.motor_packets += 1
                moving = False
                for i in range(6):
                    b0, b1, b2 = pkt[1 + 3 * i: 4 + 3 * i]
                    payload = ((b0 & 0x7F) << 14) | ((b1 & 0x7F) << 7) | (b2 & 0x7F)
                    on = (payload >> 15) & 1
                    d = (payload >> 14) & 1
                    speed = payload & 0x3FFF
                    if on and speed >= 11:
                        moving = True
                        self.max_sps = max(self.max_sps, speed)
                        sim.rate[i] = speed if d else -speed
                    else:
                        sim.rate[i] = 0
                if moving and not self.enabled:
                    self.motor_while_off += 1
            elif cmd == 0x14:
                if sim.legs is None:
                    self._reply(_frame([0] * 6, sim.session, 0x3F))
                else:
                    bad = sum(1 << i for i in range(6) if not sim.mag_stat[i] & 0x20)
                    self._reply(_frame(sim.counts(), sim.session, bad))
            elif cmd == 0x15:
                self._reply(_diag_frame(sim))
            else:
                self._reply(bytes([0xFE]))
        return len(pkt)

    def read(self, n=1):
        with self._rlock:
            out = bytes(self._replies[:n])
            del self._replies[:n]
        return out

    def reset_input_buffer(self):
        with self._rlock:
            self._replies.clear()

    def close(self):
        with self.sim.lock:
            self.sim.advance()
            self.sim.rate[:] = 0          # like the firmware's command timeout
        self.is_open = False


class DryCommand(Command):
    dry = True

    def __init__(self, offset=0, port=None):
        # Deliberately not calling Command.__init__ -- it opens a real port.
        self.ser = _FakePort()
        self.OFFSET = offset
        self.command_dict = {'Enable': 0x10, 'Disable': 0x11, 'Motor': 0x12}
        self.package = [0x0000] * 6

    def print(self):
        self.ser.read(self.ser.in_waiting)
        print(self.summary())

    def summary(self):
        p = self.ser
        txt = (f'dry run: {p.motor_packets} motor packets, '
               f'peak {p.max_sps} steps/s')
        if p.malformed:
            txt += f', {p.malformed} MALFORMED'
        if p.motor_while_off:
            txt += f', {p.motor_while_off} sent while OFF'
        return txt


def make_dry_enc(model):
    """DryCommand with the encoder reader on top (enc_link imports COMMAND,
    so this is built on demand to keep the import order simple)."""
    from enc_link import EncMixin

    class DryEncCommand(EncMixin, DryCommand):
        def __init__(self, model):
            DryCommand.__init__(self)
            self._enc_init(model)

        def print(self):
            print(self.summary())

    return DryEncCommand(model)
