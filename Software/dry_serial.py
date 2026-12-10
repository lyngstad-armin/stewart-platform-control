"""
dry_serial.py
Hardware-free stand-in for COMMAND.Command, used when "Dry run" is ticked.

DryCommand builds packets with the real Command.send_command() encoder, so
the encoding path is exercised exactly as on hardware, but writes them to a
fake port that decodes them the same way firmware main.py does and answers
with the same reply bytes (1 = ON, 2 = OFF, 6 = MOTOR, 0xFE = unknown).
Nothing is sent anywhere. summary() reports what would have been sent.
"""

from COMMAND import Command

STEP_CAP = 2 ** 14 - 1


class _FakePort:
    """Just enough of a pyserial port for Command and the two run loops."""

    def __init__(self):
        self.is_open = True
        self._replies = bytearray()
        self.packets = 0
        self.motor_packets = 0
        self.max_sps = 0
        self.malformed = 0
        self.motor_while_off = 0
        self.enabled = False

    @property
    def in_waiting(self):
        return len(self._replies)

    def write(self, pkt):
        if not self.is_open:
            raise OSError('dry-run port is closed')
        pkt = bytes(pkt)
        self.packets += 1
        # Same framing rules the firmware relies on: 19 bytes, command byte
        # with the top bit clear, every parameter byte with it set.
        if len(pkt) != 19 or pkt[0] & 0x80 or any(not (b & 0x80) for b in pkt[1:]):
            self.malformed += 1
            self._replies.append(0xFE)
            return len(pkt)
        cmd = pkt[0]
        if cmd == 0x10:
            self.enabled = True
            self._replies.append(1)
        elif cmd == 0x11:
            self.enabled = False
            self._replies.append(2)
        elif cmd == 0x12:
            self.motor_packets += 1
            moving = False
            for i in range(6):
                b0, b1, b2 = pkt[1 + 3 * i: 4 + 3 * i]
                payload = ((b0 & 0x7F) << 14) | ((b1 & 0x7F) << 7) | (b2 & 0x7F)
                on = (payload >> 15) & 1
                speed = payload & 0x3FFF
                if on and speed > 0:
                    moving = True
                    self.max_sps = max(self.max_sps, speed)
            if moving and not self.enabled:
                self.motor_while_off += 1
            self._replies.append(6)
        else:
            self._replies.append(0xFE)
        return len(pkt)

    def read(self, n=1):
        out = bytes(self._replies[:n])
        del self._replies[:n]
        return out

    def reset_input_buffer(self):
        self._replies.clear()

    def close(self):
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
