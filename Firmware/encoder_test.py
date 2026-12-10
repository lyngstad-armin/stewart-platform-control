"""
encoder_test.py -- bench test for six AS5600 encoders behind an I2C multiplexer
(Adafruit STEMMA QT AS5600 boards + a TCA9548A-style mux), on a Raspberry Pi Pico.

Run it from Thonny (it does not touch main.py). Stop main.py first: press Stop /
Ctrl-C in Thonny, then open this file and press Run.

What it does
  1. Disables the motor drivers (same enable pins as main.py), so the legs can
     be turned by hand and nothing moves on its own.
  2. Opens I2C on GP26 (SDA) / GP27 (SCL) and scans for the multiplexer.
  3. Surveys all 8 mux channels and lists what answers on each one.
  4. Checks every AS5600 it found: magnet detected / too weak / too strong,
     AGC (field strength) and magnitude.
  5. Live view: angle, counted turns and leg travel for each encoder, plus how
     fast one full sweep of all encoders is -- which sets the fastest leg speed
     the turn counting can follow. Ctrl-C to stop; a summary prints at the end.

Needs MicroPython 1.17 or newer (for f-strings).
"""

from machine import Pin, I2C, SoftI2C
import time

# ---------------------------------------------------------------------------
# Settings -- edit these
# ---------------------------------------------------------------------------
SDA_PIN = 26            # GP26 = I2C1 SDA on the Pico
SCL_PIN = 27            # GP27 = I2C1 SCL
I2C_ID = 1
I2C_FREQ = 400_000      # the TCA9548A is rated for 400 kHz

MUX_ADDRESSES = range(0x70, 0x78)   # TCA9548A: 0x70 by default, A0-A2 move it up
AS5600_ADDR = 0x36                  # fixed on the AS5600

# Which mux channel each leg's encoder is on, in leg order (Leg1..Leg6).
# None = use the AS5600s the survey finds, in channel order.
ENCODER_CHANNELS = None             # e.g. [0, 1, 2, 3, 4, 5]

# Leg travel per motor revolution (mm). Only used to show travel in mm and the
# speed limit of the turn counting. 400 steps per turn at 96 steps/mm (app.FACTOR).
LEAD_MM = 400 / 96

DISABLE_MOTORS = True
MOTOR_ENABLE_PINS = (4, 7, 10, 13, 16, 19)   # same as main.py; 0 = current off

PRINT_EVERY_MS = 200
LIVE_SECONDS = 0        # 0 = run until Ctrl-C

# AS5600 registers (datasheet)
REG_STATUS = 0x0B       # bit5 MD magnet detected, bit4 ML too weak, bit3 MH too strong
REG_RAW_ANGLE = 0x0C    # 12-bit, 2 bytes
REG_AGC = 0x1A          # automatic gain: 0-128 at 3.3 V (0-255 at 5 V)
REG_MAGNITUDE = 0x1B    # 12-bit, 2 bytes

COUNTS = 4096           # counts per revolution


# ---------------------------------------------------------------------------
# Bus helpers
# ---------------------------------------------------------------------------
def disable_motors():
    for p in MOTOR_ENABLE_PINS:
        Pin(p, Pin.OUT, value=0)
    print('Motor drivers disabled (legs can be turned by hand).')


def open_bus():
    """Hardware I2C1 on GP26/27. If nothing answers, try the two pins swapped
    (a common wiring mix-up) with software I2C, and say so."""
    i2c = I2C(I2C_ID, sda=Pin(SDA_PIN), scl=Pin(SCL_PIN), freq=I2C_FREQ)
    found = i2c.scan()
    if found:
        print(f'I2C{I2C_ID} on SDA=GP{SDA_PIN} SCL=GP{SCL_PIN} at {I2C_FREQ // 1000} kHz')
        return i2c, found
    swapped = SoftI2C(sda=Pin(SCL_PIN), scl=Pin(SDA_PIN), freq=I2C_FREQ)
    found = swapped.scan()
    if found:
        print(f'!! Nothing on SDA=GP{SDA_PIN}/SCL=GP{SCL_PIN}, but devices answer with the '
              f'pins SWAPPED (SDA=GP{SCL_PIN}, SCL=GP{SDA_PIN}). Check the wiring.')
        print('   Continuing with software I2C on the swapped pins.')
        return swapped, found
    return i2c, []


def hexlist(addrs):
    return ', '.join(f'0x{a:02X}' for a in addrs) or 'nothing'


def select(i2c, mux, channel):
    """Route the bus to one mux channel (None = all channels off)."""
    i2c.writeto(mux, bytes([0 if channel is None else 1 << channel]))


def read12(i2c, reg):
    d = i2c.readfrom_mem(AS5600_ADDR, reg, 2)
    return ((d[0] & 0x0F) << 8) | d[1]


def magnet_status(i2c):
    s = i2c.readfrom_mem(AS5600_ADDR, REG_STATUS, 1)[0]
    if not s & 0x20:
        return 'NO MAGNET', False
    if s & 0x10:
        return 'magnet TOO WEAK (too far)', False
    if s & 0x08:
        return 'magnet TOO STRONG (too close)', False
    return 'magnet OK', True


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def survey(i2c, mux):
    """List what answers on each mux channel. The mux itself answers on every
    channel, so it is left out of the per-channel lists."""
    print('\nChannel survey:')
    encoders = []
    for ch in range(8):
        try:
            select(i2c, mux, ch)
            devs = [a for a in i2c.scan() if a not in MUX_ADDRESSES]
        except OSError as e:
            print(f'  ch{ch}: bus error ({e})')
            continue
        tag = '  <- AS5600' if AS5600_ADDR in devs else ''
        print(f'  ch{ch}: {hexlist(devs)}{tag}')
        if AS5600_ADDR in devs:
            encoders.append(ch)
    select(i2c, mux, None)
    return encoders


def check_encoders(i2c, mux, channels):
    print('\nMagnet check (turn each shaft a little; AGC should stay mid-range):')
    all_ok = True
    for leg, ch in enumerate(channels, 1):
        try:
            select(i2c, mux, ch)
            text, ok = magnet_status(i2c)
            agc = i2c.readfrom_mem(AS5600_ADDR, REG_AGC, 1)[0]
            mag = read12(i2c, REG_MAGNITUDE)
            raw = read12(i2c, REG_RAW_ANGLE)
        except OSError as e:
            print(f'  Leg{leg} (ch{ch}): read failed ({e})')
            all_ok = False
            continue
        all_ok &= ok
        hint = ''
        if ok and agc < 20:
            hint = '  (AGC low: field strong, magnet close)'
        elif ok and agc > 110:
            hint = '  (AGC high: field weak, magnet far or off-centre)'
        print(f'  Leg{leg} (ch{ch}): {text:28s} AGC {agc:3d}  magnitude {mag:4d}  '
              f'angle {raw * 360 / COUNTS:6.1f} deg{hint}')
    select(i2c, mux, None)
    return all_ok


def live(i2c, mux, channels):
    """Read all encoders as fast as possible, count turns, print a few times a
    second. Turn counting needs less than half a revolution between two reads
    of the same encoder, so the sweep time sets the fastest leg it can follow."""
    n = len(channels)
    last = [None] * n
    turns = [0] * n
    errors = [0] * n
    sweeps = 0
    sweep_us_sum = 0
    sweep_us_max = 0
    t_start = time.ticks_ms()
    t_print = t_start
    print('\nLive (Ctrl-C to stop). Columns: angle deg / turns / travel mm\n')
    try:
        while True:
            t0 = time.ticks_us()
            for i, ch in enumerate(channels):
                try:
                    select(i2c, mux, ch)
                    raw = read12(i2c, REG_RAW_ANGLE)
                except OSError:
                    errors[i] += 1
                    continue
                if last[i] is not None:
                    d = raw - last[i]
                    if d > COUNTS // 2:
                        turns[i] -= 1          # wrapped backwards past 0
                    elif d < -COUNTS // 2:
                        turns[i] += 1          # wrapped forwards past 4095
                last[i] = raw
            dt = time.ticks_diff(time.ticks_us(), t0)
            sweeps += 1
            sweep_us_sum += dt
            if dt > sweep_us_max:
                sweep_us_max = dt

            now = time.ticks_ms()
            if time.ticks_diff(now, t_print) >= PRINT_EVERY_MS:
                t_print = now
                cols = []
                for i in range(n):
                    if last[i] is None:
                        cols.append(f'L{i + 1}   ---  ')
                        continue
                    pos = turns[i] + last[i] / COUNTS
                    cols.append(f'L{i + 1} {last[i] * 360 / COUNTS:5.1f} {turns[i]:+3d} '
                                f'{pos * LEAD_MM:+7.2f}')
                avg = sweep_us_sum / sweeps
                err = sum(errors)
                print(' | '.join(cols) + f' || sweep {avg / 1000:.2f} ms'
                      + (f'  ERR {err}' if err else ''))
            if LIVE_SECONDS and time.ticks_diff(now, t_start) > LIVE_SECONDS * 1000:
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            select(i2c, mux, None)
        except OSError:
            pass

    if not sweeps:
        return
    avg_s = sweep_us_sum / sweeps / 1e6
    worst_s = sweep_us_max / 1e6
    rev_s = 0.5 / worst_s                # < half a turn between reads, worst case
    print('\nSummary')
    print(f'  sweeps            {sweeps}  ({1 / avg_s:.0f} Hz average, all {n} encoders)')
    print(f'  sweep time        avg {avg_s * 1000:.2f} ms, worst {worst_s * 1000:.2f} ms')
    print(f'  turn counting OK  up to {rev_s:.0f} rev/s = {rev_s * LEAD_MM:.0f} mm/s leg speed '
          f'(worst-case sweep, {LEAD_MM:g} mm/rev)')
    print('  read errors       ' + ', '.join(f'L{i + 1}:{e}' for i, e in enumerate(errors)))
    print('  final positions   (turns counted since start + current shaft angle)')
    for i in range(n):
        if last[i] is None:
            print(f'    Leg{i + 1}: never read')
            continue
        rev = turns[i] + last[i] / COUNTS
        print(f'    Leg{i + 1}: {turns[i]:+d} turns + {last[i] * 360 / COUNTS:5.1f} deg '
              f'= {rev:+.3f} rev = {rev * LEAD_MM:+.2f} mm')


# ---------------------------------------------------------------------------
def main():
    if DISABLE_MOTORS:
        disable_motors()
    i2c, found = open_bus()
    print(f'Main bus scan: {hexlist(found)}')
    if not found:
        print('Nothing answers. Check power to the STEMMA QT chain, GND, and that the '
              'mux board is connected to GP26/GP27.')
        return
    muxes = [a for a in found if a in MUX_ADDRESSES]
    if not muxes:
        print('No multiplexer found at 0x70-0x77. If an AS5600 (0x36) is listed above, '
              'it is wired directly to the bus rather than through the mux.')
        return
    mux = muxes[0]
    print(f'Multiplexer at 0x{mux:02X}' + (f' (also seen: {hexlist(muxes[1:])})' if len(muxes) > 1 else ''))

    select(i2c, mux, None)
    stray = [a for a in i2c.scan() if a not in MUX_ADDRESSES]
    if stray:
        print(f'Note: with all mux channels off, {hexlist(stray)} still answer '
              '(something is on the main bus, upstream of the mux).')

    found_enc = survey(i2c, mux)
    channels = ENCODER_CHANNELS if ENCODER_CHANNELS is not None else found_enc
    print(f'\nEncoders found on channels {found_enc}; using {channels} as Leg1..Leg{len(channels)}.')
    missing = [ch for ch in channels if ch not in found_enc]
    if missing:
        print(f'!! ENCODER_CHANNELS lists channels with no AS5600: {missing}')
    if len(found_enc) != 6:
        print(f'!! Expected 6 encoders, found {len(found_enc)}.')
    if not channels:
        return

    if check_encoders(i2c, mux, channels):
        print('All magnets OK.')
    else:
        print('!! Fix the magnets above before trusting the readings.')
    live(i2c, mux, channels)


main()
