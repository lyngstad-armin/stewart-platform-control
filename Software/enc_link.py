"""
enc_link.py -- the PC side of the leg encoders.

Pieces
  EncCommand      COMMAND.Command plus a reader thread. After every MOTOR packet
                  it sends READ; the Pico answers with one encoder frame, which
                  the reader thread decodes. The thread reads continuously, so
                  replies can never pile up in the USB buffer again.
  EncoderModel    Per-leg calibration (sign, mm per motor revolution, the shaft
                  angle at home) and the current reference, which together turn
                  raw counts into leg lengths.
  enc_check()     Called by the control loops once per tick with the loop's
                  estimate of where the legs are. Raises EncoderFault if a leg
                  falls behind (missed steps, an obstruction) -- the loop then
                  stops the motors. With closed loop on it also returns a small
                  correction (mm per leg) that the loop adds to its estimate, so
                  the next speeds it sends make up the difference.
  forward_kinematics()
                  Measured leg lengths -> platform pose, by Newton iteration on
                  the existing IK.

Reference after a Pico reboot
  The encoders count turns only while the Pico is powered. After a reboot only
  the angle within one turn is known. Given the saved pose, each leg's position
  is known to within a fraction of a turn, and the angle then pins it down
  exactly ("snap"). That only works if the saved pose is within about a third
  of a lead-screw turn of the truth; otherwise the snap is refused and the
  platform must be put at home and referenced there.
"""

import json
import os
import threading
import time
import collections

import numpy as np

from COMMAND import Command

COUNTS = 4096
FRAME_ID = 0x20
FRAME_LEN = 24
CMD_READ = 0x14
CMD_DIAG = 0x15
DIAG_ID = 0x21
DIAG_LEN = 28
VALUE_OFFSET = 1 << 20

# Fault check: a leg may be this far from where it should be, plus its speed
# times this latency allowance, before it counts as a fault.
FAULT_TOL_MM = 1.5
FAULT_LATENCY_S = 0.03
FAULT_TICKS = 4              # consecutive bad checks before stopping
STALE_FAULT_S = 0.5          # no encoder data this long during a run = fault
SNAP_LIMIT = 0.3             # refuse a snap that moves a leg > 0.3 of a turn

# Closed loop. Each new frame moves the loop's leg estimate a fraction of the
# way to the measurement. Small errors at speed are mostly timing (when the
# frame was really taken), so the dead band grows with leg speed; the
# correction mostly happens when a leg is slow or still.
SAMPLE_DELAY_S = 0.002       # frame taken this long before it arrives (USB + I2C sweep)
CL_GAIN = 0.25               # fraction of the error taken out per frame
CL_MAX_STEP_MM = 0.1         # never more than this per frame (= 8 mm/s extra at 80 Hz)
CL_DEADBAND_MM = 0.015       # ~1.5 steps at 96 steps/mm: no hunting at standstill
CL_DEADBAND_S = 0.004        # + leg speed x this


class EncoderFault(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------
def decode_frame(b):
    """24 bytes -> (counts[6], session, status) or None if invalid."""
    if len(b) != FRAME_LEN or b[0] != FRAME_ID:
        return None
    if any(not (x & 0x80) for x in b[1:]):
        return None
    if b[23] != (0x80 | (sum(b[:23]) & 0x7F)):
        return None
    vals = []
    for i in range(7):
        b0, b1, b2 = b[1 + 3 * i: 4 + 3 * i]
        vals.append((((b0 & 0x7F) << 14) | ((b1 & 0x7F) << 7) | (b2 & 0x7F)) - VALUE_OFFSET)
    return vals[:6], vals[6], b[22] & 0x7F


def decode_diag(b):
    """28 bytes -> dict(stat, agc, errs (6 each), found = channel mask) or None."""
    if len(b) != DIAG_LEN or b[0] != DIAG_ID:
        return None
    if any(not (x & 0x80) for x in b[1:]):
        return None
    if b[27] != (0x80 | (sum(b[:27]) & 0x7F)):
        return None
    stat, agc, errs = [], [], []
    for i in range(6):
        q = b[1 + 4 * i: 5 + 4 * i]
        stat.append(q[0] & 0x7F)
        agc.append(((q[1] & 0x7F) << 7) | (q[2] & 0x7F))
        errs.append(q[3] & 0x7F)
    found = (b[25] & 0x7F) | ((b[26] & 0x01) << 7)
    return {'stat': stat, 'agc': agc, 'errs': errs, 'found': found}


def magnet_text(diag, i):
    """Short description of leg i from a diagnostics frame."""
    st, e = diag['stat'][i], diag['errs'][i]
    if e >= 127 and st == 0:
        return 'no encoder'
    if not st & 0x20:
        return 'no magnet' if not e else f'no magnet, {e} I2C err'
    txt = 'too weak' if st & 0x10 else 'too strong' if st & 0x08 else 'ok'
    return txt + (f', {e} I2C err' if e else '')


class FrameParser:
    """Pulls encoder and diagnostics frames out of the byte stream; everything
    else (ON/OFF acknowledgements, firmware error text) goes to `other`."""

    def __init__(self):
        self.buf = bytearray()
        self.other = bytearray()
        self.diags = []

    def feed(self, data):
        self.buf.extend(data)
        frames = []
        while self.buf:
            if self.buf[0] == DIAG_ID:
                if len(self.buf) < DIAG_LEN:
                    break
                d = decode_diag(bytes(self.buf[:DIAG_LEN]))
                if d is None:
                    self.other.append(self.buf.pop(0))
                    continue
                del self.buf[:DIAG_LEN]
                self.diags.append(d)
                continue
            if self.buf[0] != FRAME_ID:
                self.other.append(self.buf.pop(0))
                continue
            if len(self.buf) < FRAME_LEN:
                break
            f = decode_frame(bytes(self.buf[:FRAME_LEN]))
            if f is None:
                self.other.append(self.buf.pop(0))     # not a frame after all
                continue
            del self.buf[:FRAME_LEN]
            frames.append(f)
        if len(self.other) > 4096:
            del self.other[:-4096]
        return frames


# ---------------------------------------------------------------------------
# Calibration + reference
# ---------------------------------------------------------------------------
class EncoderModel:
    def __init__(self, cal_path, home_legs):
        self.cal_path = cal_path
        self.home_legs = np.asarray(home_legs, float)
        self.cal = None           # {'sign', 'mm_per_rev', 'home_raw', 'enc_index'}: 6 each
        self.raw_mode = False     # True during calibration: frames in the Pico's order
        self.ref = None           # {'session': int, 'offset': [6]}
        self.dev = 0.0            # live: largest |measured - expected| leg error, mm
        self.peak = 0.0           # largest since the run started
        self.last_t = 0.0
        self.closed_loop = False  # set by the app
        self.corr_total = np.zeros(6)   # closed-loop corrections this run, mm
        # samples for the Encoders tab: dicts with t, counts, status and,
        # when known, meas / exp (leg lengths, mm) and corr (mm, this frame)
        self.trace = collections.deque(maxlen=5000)
        self.load()

    # -- calibration file --
    def load(self):
        try:
            with open(self.cal_path) as f:
                c = json.load(f)
            if all(len(c.get(k, [])) == 6 for k in ('sign', 'mm_per_rev', 'home_raw')):
                self.cal = c
        except (OSError, ValueError):
            self.cal = None

    def save(self):
        with open(self.cal_path, 'w') as f:
            json.dump(self.cal, f, indent=2)

    @property
    def calibrated(self):
        return self.cal is not None

    def order(self):
        """Which encoder (position in the Pico's frame) belongs to Leg1..Leg6,
        as Calibrate found it; None = same order."""
        if self.raw_mode or self.cal is None:
            return None
        idx = self.cal.get('enc_index')
        return None if idx is None or list(idx) == list(range(6)) else list(idx)

    def referenced(self, session):
        return self.ref is not None and self.ref['session'] == session

    # -- counts <-> legs --
    def _k(self):
        s = np.array(self.cal['sign'], float)
        mmpr = np.array(self.cal['mm_per_rev'], float)
        return s, mmpr

    def legs(self, counts):
        """Measured leg lengths (mm). Needs calibration and a reference."""
        s, mmpr = self._k()
        c = np.asarray(counts, float)
        off = np.asarray(self.ref['offset'], float)
        return self.home_legs + s * (c - off) * mmpr / COUNTS

    def reference_at_home(self, counts, session):
        """The platform is at home right now: these counts mean extension 0."""
        self.ref = {'session': session, 'offset': [int(c) for c in counts]}

    def snap(self, counts, session, legs_expected):
        """Reference from an expected pose (the saved one): for each leg pick
        the whole number of turns that puts it nearest the expected length;
        the angle within the turn does the rest. Returns (corrections_mm,
        ok): correction = measured - expected; ok is False if any leg had to
        move more than SNAP_LIMIT of a turn (the saved pose can't be trusted
        enough to pick the turn)."""
        s, mmpr = self._k()
        c = np.asarray(counts, float)
        home_raw = np.asarray(self.cal['home_raw'], float)
        e = np.asarray(legs_expected, float) - self.home_legs
        m = np.round(((c - home_raw) - s * e * COUNTS / mmpr) / COUNTS)
        offset = home_raw + m * COUNTS
        measured = s * (c - offset) * mmpr / COUNTS
        corr = measured - e
        ok = bool(np.all(np.abs(corr) <= SNAP_LIMIT * mmpr))
        if ok:
            self.ref = {'session': session, 'offset': [int(o) for o in offset]}
        return corr, ok


# ---------------------------------------------------------------------------
# Serial link with a reader thread
# ---------------------------------------------------------------------------
class EncMixin:
    """Adds encoder telemetry to a Command-like class. Call _enc_init() after
    the port exists."""

    def _enc_init(self, model):
        self.model = model
        self._wlock = threading.Lock()
        self._parser = FrameParser()
        self.latest = None            # (counts, session, status, t_received)
        self.frames = 0
        self._new = threading.Event()
        self.diag = None              # latest diagnostics frame (dict)
        self._new_diag = threading.Event()
        self._stop_reader = threading.Event()
        self._hist = collections.deque(maxlen=16)   # (t, legs_expected)
        self._seen = 0                # frame counter already used for a correction
        self._bad = 0
        self._flagged = {}
        self._first_check = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    # writes from the loop thread and (READ) helpers never interleave
    def send_command(self, cmd_id):
        with self._wlock:
            super().send_command(cmd_id)

    def MOTOR(self):
        super().MOTOR()
        self.READ()

    def READ(self):
        self.send_command(CMD_READ)

    def _read_loop(self):
        while not self._stop_reader.is_set():
            try:
                n = self.ser.in_waiting
                data = self.ser.read(n) if n else b''
            except Exception:
                return                       # port closed
            if not data:
                time.sleep(0.001)
                continue
            for f in self._parser.feed(data):
                counts, session, status = f
                idx = self.model.order()
                if idx:                      # put the encoders in leg order
                    counts = [counts[k] for k in idx]
                    status = sum(((status >> k) & 1) << j for j, k in enumerate(idx))
                self.latest = (counts, session, status, time.perf_counter())
                self.frames += 1
                self._new.set()
            while self._parser.diags:
                d = self._parser.diags.pop(0)
                idx = self.model.order()
                if idx:
                    d = dict(d, **{key: [d[key][k] for k in idx] for key in ('stat', 'agc', 'errs')})
                self.diag = d
                self._new_diag.set()

    def wait_frame(self, timeout=0.3):
        """Ask for a fresh frame and wait for it."""
        self._new.clear()
        self.READ()
        if not self._new.wait(timeout):
            raise EncoderFault('no answer from the encoders (old firmware, or encoders not found?)')
        return self.latest

    def read_diag(self, timeout=0.3):
        """Per-leg magnet status / gain / I2C errors, or None (old firmware)."""
        self._new_diag.clear()
        self.send_command(CMD_DIAG)
        return self.diag if self._new_diag.wait(timeout) else None

    def print(self):                          # replaces Command.print (reader owns the port)
        if self._parser.other:
            print(bytes(self._parser.other))

    def close_reader(self):
        self._stop_reader.set()

    # -- fault check (+ closed-loop correction), once per control tick ------
    def _expected_at(self, t):
        """Linear interpolation of the logged estimates at time t."""
        h = self._hist
        if len(h) == 1 or t <= h[0][0]:
            return h[0][1] if t <= h[0][0] else h[-1][1]
        for k in range(len(h) - 1, 0, -1):
            t0, e0 = h[k - 1]
            t1, e1 = h[k]
            if t0 <= t:
                a = min((t - t0) / max(t1 - t0, 1e-6), 1.5)   # mild extrapolation at the end
                return e0 + (e1 - e0) * a
        return h[0][1]

    def enc_check(self, legs_expected):
        """legs_expected: the loop's estimate of the legs right now. Returns
        the correction to add to that estimate (zeros unless closed loop is
        on and a new frame says the legs are elsewhere)."""
        m = self.model
        zero = np.zeros(6)
        now = time.perf_counter()
        exp = np.asarray(legs_expected, float)
        self._hist.append((now, exp))
        if self._first_check is None:
            self._first_check = now
        f = self.latest
        if f is None or not (m.calibrated and m.referenced(f[1])):
            if f is not None and m.ref is not None and f[1] != m.ref['session']:
                raise EncoderFault('the Pico rebooted during the run (turn counts lost)')
            return zero
        counts, session, status, t_rx = f
        if now - t_rx > STALE_FAULT_S and now - self._first_check > STALE_FAULT_S:
            raise EncoderFault(f'no encoder data for {now - t_rx:.1f} s')
        if self.frames == self._seen:
            return zero                      # nothing new since last tick
        self._seen = self.frames

        t_s = t_rx - SAMPLE_DELAY_S
        ref_exp = self._expected_at(t_s)
        if len(self._hist) > 1:
            (ta, ea), (tb, eb) = self._hist[-2], self._hist[-1]
            speed = np.abs(eb - ea) / max(tb - ta, 1e-3)
        else:
            speed = zero

        meas = m.legs(counts)
        dev = meas - ref_exp
        m.dev = float(np.max(np.abs(dev)))
        m.peak = max(m.peak, m.dev)
        m.last_t = now

        corr = zero
        if m.closed_loop:
            band = CL_DEADBAND_MM + speed * CL_DEADBAND_S
            excess = np.sign(dev) * np.maximum(np.abs(dev) - band, 0.0)
            corr = np.clip(CL_GAIN * excess, -CL_MAX_STEP_MM, CL_MAX_STEP_MM)
            if np.any(corr):
                # the estimate was off all along: shift the whole log, so the
                # next frames (taken before this correction acts) aren't
                # corrected for a second time
                self._hist = collections.deque(((t, e + corr) for t, e in self._hist),
                                               maxlen=self._hist.maxlen)
                m.corr_total = m.corr_total + corr
        m.trace.append({'t': t_s, 'counts': list(counts), 'status': status,
                        'meas': meas, 'exp': ref_exp, 'corr': corr})

        allow = FAULT_TOL_MM + speed * FAULT_LATENCY_S
        over = np.abs(dev) > allow
        self._bad = self._bad + 1 if over.any() else 0
        if self._bad >= FAULT_TICKS:
            i = int(np.argmax(np.abs(dev) - allow))
            raise EncoderFault(f'Leg{i + 1} is {dev[i]:+.1f} mm from where it should be '
                               '(missed steps or something in the way)')
        # an encoder that keeps reporting trouble for half a second
        for i in range(6):
            if status >> i & 1:
                self._flagged.setdefault(i, now)
                if now - self._flagged[i] > 0.5:
                    raise EncoderFault(f'encoder Leg{i + 1} unreliable (read errors or magnet)')
            else:
                self._flagged.pop(i, None)
        return corr


class EncCommand(EncMixin, Command):
    def __init__(self, port, model):
        Command.__init__(self, port=port)
        self._enc_init(model)


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------
def forward_kinematics(legs_fn, legs, guess, iters=12, tol=1e-6):
    """Pose [X1, X2, X3, R1, R2, R3] whose IK gives `legs`, by Newton's method
    from `guess` (the last known pose). Returns (pose, residual_mm)."""
    x = np.array(guess, float)
    target = np.asarray(legs, float)
    h = np.array([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6])
    r = np.asarray(legs_fn(x), float) - target
    for _ in range(iters):
        if np.max(np.abs(r)) < tol:
            break
        J = np.empty((6, 6))
        for j in range(6):
            dx = np.zeros(6)
            dx[j] = h[j]
            J[:, j] = (np.asarray(legs_fn(x + dx), float) - target - r) / h[j]
        x = x - np.linalg.solve(J, r)
        r = np.asarray(legs_fn(x), float) - target
    return x, float(np.max(np.abs(r)))
