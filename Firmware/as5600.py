"""
as5600.py -- six AS5600 magnetic encoders behind a TCA9548A I2C multiplexer,
with turn counting, plus the telemetry frame the PC asks for with READ.

Copy to the Pico next to main.py.

Counts
  Each encoder gives 4096 counts per motor revolution. `count[i]` is a running
  total since boot: it starts at the shaft angle (0..4095) and adds the signed
  change every sweep, so whole turns are counted. That only works if a shaft
  turns less than half a revolution between two reads -- one sweep of all six
  takes a few ms, which allows well over 100 rev/s.

  After a reboot the turn count is gone (only the angle within one turn is
  known). The PC re-establishes absolute position from its saved pose and the
  angle -- see enc_link.py on the PC.

Telemetry frame (reply to READ, 24 bytes)
  0x20                       frame id (top bit clear, like a command byte)
  7 x 3 bytes                Leg1..Leg6 counts, then the session id; each value
                             + 2^20, as 21 bits in three 7-bit bytes, top bit set
  1 byte                     0x80 | status: bit i set = leg i unusable
                             (no magnet detected, ERR_LIMIT failed reads in a
                             row, or no encoder on that leg's channel)
  1 byte                     0x80 | (sum of the 23 bytes before it) & 0x7F

  Magnet too weak / too strong is NOT in the status bits: the chip's gain is at
  its limit but the angle is still good. It shows in the diagnostics.

Diagnostics frame (reply to DIAG, 28 bytes)
  0x21
  6 x 4 bytes                per leg: STATUS register (bit5 MD detected, bit4 ML
                             too weak, bit3 MH too strong), AGC as 2 bytes (7+7
                             bits), failed reads since boot (max 127); top bits set
  2 bytes                    channels where an AS5600 answered at boot, 8 bits
                             (7 + 1), top bits set
  1 byte                     0x80 | checksum, as above
"""

COUNTS = 4096
AS5600_ADDR = 0x36
REG_STATUS = 0x0B
REG_RAW_ANGLE = 0x0C
REG_AGC = 0x1A
ERR_LIMIT = 3                   # failed reads in a row before a leg is flagged

FRAME_ID = 0x20
FRAME_LEN = 24
DIAG_ID = 0x21
DIAG_LEN = 28
VALUE_OFFSET = 1 << 20          # values sent as value + 2^20 (fits 21 bits)
VALUE_MAX = (1 << 21) - 1


class Encoders:
    def __init__(self, i2c, mux_addr, channels, found_mask=0):
        """channels: mux channel per leg, None = no encoder for that leg."""
        self.i2c = i2c
        self.mux = mux_addr
        self.channels = list(channels)
        self.found_mask = found_mask
        n = len(self.channels)
        self.count = [0] * n        # counts since boot (turns * 4096 + angle)
        self.last = [None] * n      # last raw angle
        self.err = [0] * n          # consecutive read failures
        self.err_total = [0] * n    # failed reads since boot
        self.bad = [False] * n      # no magnet detected (from the status register)
        self.stat = [0] * n         # last STATUS register value
        self.agc = [0] * n          # last AGC value
        self._stat_i = 0
        self._sel_buf = bytearray(1)

    def _select(self, ch):
        self._sel_buf[0] = 1 << ch
        self.i2c.writeto(self.mux, self._sel_buf)

    def update(self):
        """One sweep: read every raw angle and count turns; check one magnet."""
        for i, ch in enumerate(self.channels):
            if ch is None:
                continue
            try:
                self._select(ch)
                d = self.i2c.readfrom_mem(AS5600_ADDR, REG_RAW_ANGLE, 2)
            except OSError:
                if self.err[i] < 255:
                    self.err[i] += 1
                if self.err_total[i] < 127:
                    self.err_total[i] += 1
                continue
            raw = ((d[0] & 0x0F) << 8) | d[1]
            self.err[i] = 0
            last = self.last[i]
            if last is None:
                self.count[i] = raw
            else:
                step = raw - last
                if step > COUNTS // 2:
                    step -= COUNTS            # wrapped backwards past 0
                elif step < -(COUNTS // 2):
                    step += COUNTS            # wrapped forwards past 4095
                self.count[i] += step
            self.last[i] = raw

        # magnet status + gain, one leg per sweep (they rarely change)
        i = self._stat_i
        self._stat_i = (i + 1) % len(self.channels)
        if self.channels[i] is not None:
            try:
                self._select(self.channels[i])
                s = self.i2c.readfrom_mem(AS5600_ADDR, REG_STATUS, 1)[0]
                self.stat[i] = s
                self.bad[i] = not (s & 0x20)
                self.agc[i] = self.i2c.readfrom_mem(AS5600_ADDR, REG_AGC, 1)[0]
            except OSError:
                pass

    def status_bits(self):
        b = 0
        for i in range(len(self.channels)):
            if (self.channels[i] is None or self.err[i] >= ERR_LIMIT or self.bad[i]
                    or self.last[i] is None):
                b |= 1 << i
        return b

    def diag_frame(self):
        out = bytearray([DIAG_ID])
        for i in range(6):
            if i < len(self.channels):
                st, agc, e = self.stat[i], self.agc[i], self.err_total[i]
            else:
                st, agc, e = 0, 0, 127
            out.append(0x80 | (st & 0x7F))
            out.append(0x80 | ((agc >> 7) & 0x7F))
            out.append(0x80 | (agc & 0x7F))
            out.append(0x80 | min(e, 127))
        out.append(0x80 | (self.found_mask & 0x7F))
        out.append(0x80 | ((self.found_mask >> 7) & 0x01))
        s = 0
        for b in out:
            s += b
        out.append(0x80 | (s & 0x7F))
        return out


def _put21(out, v):
    v += VALUE_OFFSET
    if v < 0:
        v = 0
    elif v > VALUE_MAX:
        v = VALUE_MAX
    out.append(0x80 | ((v >> 14) & 0x7F))
    out.append(0x80 | ((v >> 7) & 0x7F))
    out.append(0x80 | (v & 0x7F))


def encode_frame(counts, session, status):
    out = bytearray()
    out.append(FRAME_ID)
    for v in counts:
        _put21(out, v)
    _put21(out, session)
    out.append(0x80 | (status & 0x7F))
    s = 0
    for b in out:
        s += b
    out.append(0x80 | (s & 0x7F))
    return out
