import sys
import select
import time
from machine import Pin, WDT, I2C
from accel import stacy

DEBUG = True

# --- encoders -----------------------------------------------------------
# Mux channel of Leg1..Leg6. None = the channels where an AS5600 answers,
# in channel order -- exactly what encoder_test.py used. Leg order must match
# the motor order below (s1 = Leg1 ...); the PC's Calibrate checks this and
# tells you if two are swapped, e.g. then set ENC_CHANNELS = [0, 1, 3, 2, 4, 5].
ENCODERS = True
ENC_CHANNELS = None
MUX_ADDR = None            # None = find it at 0x70..0x77
I2C_SDA, I2C_SCL = 26, 27
I2C_FREQ = 400_000

# --- safety -------------------------------------------------------------
# Stop every motor if no MOTOR packet arrives for this long while any motor
# is running (PC crashed, cable pulled, app hung). The PC sends one every
# 12.5 ms during a run.
CMD_TIMEOUT_MS = 250

CMD_ON, CMD_OFF, CMD_MOTOR, CMD_READ, CMD_DIAG = 0x10, 0x11, 0x12, 0x14, 0x15
PACKET_LEN = 19            # cmd (1) + 6 x 3 parameter bytes (top bit set)


#Create Objects and Dict
s1 = stacy(2,3)
s2 = stacy(5,6)
s3 = stacy(8,9)
s4 = stacy(11,12)
s5 = stacy(14,15)
s6 = stacy(17,18)
dm = {0:s1,1:s2,2:s3,3:s4,4:s5,5:s6}
en = {0:4,1:7,2:10,3:13,4:16,5:19}

def curr_val(val):
    for i in en:
        Pin(en.get(i), Pin.OUT, value=val)

def stop_all():
    for i in range(6):
        dm.get(i).stop()

def any_active():
    for i in range(6):
        if dm.get(i).motor_active:
            return True
    return False

#Disable motor current
curr_val(0)

if DEBUG != True:
    wdt = WDT(timeout=8300)


# --- encoders ---
import as5600

def _session_id():
    """Random number per boot, so the PC can tell the Pico rebooted (and lost
    its turn counts)."""
    try:
        import os
        b = os.urandom(3)
        v = (b[0] << 16) | (b[1] << 8) | b[2]
    except Exception:
        v = time.ticks_us()
    return v & 0xFFFFF

SESSION = _session_id()
enc = None
ENC_ERROR = ''


def _find_mux(bus):
    addrs = bus.scan()
    if MUX_ADDR is not None:
        return MUX_ADDR if MUX_ADDR in addrs else None
    for a in addrs:
        if 0x70 <= a <= 0x77:
            return a
    return None


def _open_encoders():
    # Same as encoder_test.py: hardware I2C1, or software I2C on the two pins
    # swapped if nothing answers the normal way round.
    from machine import SoftI2C
    bus = I2C(1, sda=Pin(I2C_SDA), scl=Pin(I2C_SCL), freq=I2C_FREQ)
    mux = _find_mux(bus)
    if mux is None:
        bus = SoftI2C(sda=Pin(I2C_SCL), scl=Pin(I2C_SDA), freq=I2C_FREQ)
        mux = _find_mux(bus)
    if mux is None:
        raise OSError('no I2C mux found')
    found = []
    for ch in range(8):
        try:
            bus.writeto(mux, bytes([1 << ch]))
            if 0x36 in bus.scan():
                found.append(ch)
        except OSError:
            pass
    bus.writeto(mux, bytes([0]))
    mask = 0
    for ch in found:
        mask |= 1 << ch
    chans = list(ENC_CHANNELS) if ENC_CHANNELS is not None else found[:6]
    chans = (chans + [None] * 6)[:6]          # a missing encoder = flagged leg
    e = as5600.Encoders(bus, mux, chans, mask)
    e.update()
    return e


if ENCODERS:
    try:
        enc = _open_encoders()
    except Exception as e:
        enc = None
        ENC_ERROR = str(e)


def write(b):
    sys.stdout.buffer.write(b)


def handle(cmd, param):
    global last_motor_ms
    #Command ON
    if cmd == CMD_ON:
        curr_val(1)
        stop_all()
        write(bytes([1]))

    #Command OFF
    elif cmd == CMD_OFF:
        curr_val(0)
        stop_all()
        write(bytes([2]))

    #Command MOTOR DATA (no reply -- the PC asks with READ when it wants one)
    elif cmd == CMD_MOTOR:
        last_motor_ms = time.ticks_ms()
        for i in range(6):
            b0 = param[3*i]
            b1 = param[3*i + 1]
            b2 = param[3*i + 2]
            payload = ((b0 & 0x7F) << 14) | ((b1 & 0x7F) << 7) | (b2 & 0x7F)
            on = (payload >> 15) & 0x1
            direction = (payload >> 14) & 0x1
            speed = payload & 0x3FFF
            motor = dm.get(i)
            if on == 1 and speed > 0:
                # DIR set before the PWM starts
                motor.drive(speed, direction)
            else:
                if motor.motor_active == True:
                    motor.stop()

    #Command READ: reply with one encoder frame
    elif cmd == CMD_READ:
        if enc is not None:
            write(as5600.encode_frame(enc.count, SESSION, enc.status_bits()))
        else:
            write(as5600.encode_frame([0] * 6, SESSION, 0x3F))   # all legs "unreliable"

    #Command DIAG: per-leg magnet status, gain, read errors, channels found
    elif cmd == CMD_DIAG:
        if enc is not None:
            write(enc.diag_frame())
        else:
            write(as5600.Encoders(None, 0, [None] * 6).diag_frame())

    #Unrecognized command
    else:
        write(bytes([0xFE]))


poll = select.poll()
poll.register(sys.stdin, select.POLLIN)
last_motor_ms = time.ticks_ms()


def run(max_passes=None):
    """Main loop. Never waits for input: each pass takes what bytes have
    arrived, handles complete packets, reads the encoders, and checks the
    command timeout. max_passes is only for testing on a PC."""
    buf = bytearray()
    passes = 0
    while max_passes is None or passes < max_passes:
        passes += 1
        if DEBUG != True:
            wdt.feed()

        # take what has arrived (bounded, so the encoders still get read)
        n = 0
        while n < 64 and poll.poll(0):
            buf += sys.stdin.buffer.read(1)
            n += 1

        # handle complete packets; resync if a byte was ever lost:
        # a packet is a command byte (top bit clear) + 18 bytes with the top bit set
        while True:
            k = 0
            while k < len(buf) and buf[k] & 0x80:
                k += 1                      # skip stray parameter bytes
            if k:
                buf = buf[k:]
            if len(buf) < PACKET_LEN:
                break
            bad = 0
            for j in range(1, PACKET_LEN):
                if not buf[j] & 0x80:
                    bad = j                 # a new command byte inside: truncated packet
                    break
            if bad:
                buf = buf[bad:]
                continue
            cmd = buf[0]
            param = bytes(buf[1:PACKET_LEN])
            buf = buf[PACKET_LEN:]
            try:
                handle(cmd, param)
            except Exception as e:
                # Report error over serial instead of letting the script crash to REPL
                write(bytes([0xFF]))
                write(str(e).encode())
                write(b'\n')

        if enc is not None:
            enc.update()
        else:
            time.sleep_ms(1)

        # command timeout: the PC stopped talking while motors were running
        if time.ticks_diff(time.ticks_ms(), last_motor_ms) > CMD_TIMEOUT_MS and any_active():
            stop_all()


if __name__ == '__main__':
    run()
