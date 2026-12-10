"""
hid_dump.py -- raw HID dump to find which interface the SpaceMouse data is on.

    python hid_dump.py            (reads for 8 s -- move the puck, press buttons)

Bypasses pyspacemouse completely: opens EVERY 3Dconnexion HID interface
(VID 0x256F) plus any 6-DOF controller from another vendor (usage page 0x01 /
usage 0x08), reads them all at the same time, and reports per interface how
many reports arrived, which report IDs, and the first few raw reports in hex.
Writes the result to hid_dump.txt next to this file as well as the console.
"""

import os
import sys
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
lines = []


def out(s=''):
    print(s)
    lines.append(s)


def main():
    # same DLL lookup as the app: hidapi.dll next to this file or in ./lib
    if sys.platform == 'win32':
        for d in (HERE, os.path.join(HERE, 'lib')):
            if os.path.isdir(d):
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
                try:
                    os.add_dll_directory(d)
                except (OSError, AttributeError):
                    pass
    from easyhid import Enumeration

    out(f'python {sys.version.split()[0]} ({struct.calcsize("P") * 8}-bit), {sys.platform}')
    devs = Enumeration().find()
    out(f'{len(devs)} HID entries in total')

    picked = [d for d in devs
              if d.vendor_id == 0x256F or (d.usage_page, d.usage) == (0x01, 0x08)]
    out(f'{len(picked)} of them are 3Dconnexion or 6-DOF controllers:')
    for n, d in enumerate(picked):
        out(f'  [{n}] VID {d.vendor_id:04X} PID {d.product_id:04X} '
            f'if{d.interface_number} page 0x{d.usage_page:04X} usage 0x{d.usage:04X} '
            f'"{d.product_string}"')
        out(f'      {d.path}')
    if not picked:
        out('Nothing found -- Windows does not see the receiver/puck at all.')
        return

    opened = {}
    for n, d in enumerate(picked):
        try:
            d.open()
            opened[n] = {'dev': d, 'count': 0, 'ids': {}, 'samples': [], 'err': None}
        except Exception as e:
            out(f'  [{n}] open failed: {e}')

    out()
    out(f'Reading all {len(opened)} opened interfaces for {SECONDS:g} s -- '
        'MOVE THE PUCK in all directions and PRESS BOTH BUTTONS now...')
    t_end = time.time() + SECONDS
    while time.time() < t_end:
        idle = True
        for n, st in opened.items():
            if st['err']:
                continue
            try:
                data = st['dev'].read(64, timeout=0)
            except Exception as e:
                st['err'] = str(e)
                continue
            if data:
                idle = False
                st['count'] += 1
                rid = data[0]
                st['ids'][rid] = st['ids'].get(rid, 0) + 1
                raw = bytes(data).rstrip(b'\x00') or b'\x00'
                if len(st['samples']) < 6 and raw not in st['samples']:
                    st['samples'].append(raw)
        if idle:
            time.sleep(0.001)

    out()
    out('Results:')
    for n, st in opened.items():
        d = st['dev']
        head = f'  [{n}] if{d.interface_number} page 0x{d.usage_page:04X} usage 0x{d.usage:04X}'
        if st['count']:
            ids = ', '.join(f'0x{k:02X} x{v}' for k, v in sorted(st['ids'].items()))
            out(f'{head}: {st["count"]} reports  (report IDs: {ids})')
            for raw in st['samples']:
                out('        ' + raw.hex(' '))
        elif st['err']:
            out(f'{head}: read error -- {st["err"]}')
        else:
            out(f'{head}: no data')
        try:
            d.close()
        except Exception:
            pass


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        out(f'hid_dump failed: {e!r}')
    path = os.path.join(HERE, 'hid_dump.txt')
    try:
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'\nSaved to {path} -- please send me that file.')
    except OSError:
        pass
