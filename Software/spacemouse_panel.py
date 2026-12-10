"""
spacemouse_panel.py
"SpaceMouse" tab: jerry-rigged live 6-DOF jogging of the platform with a
3Dconnexion SpaceMouse (pyspacemouse), with the same live matplotlib
feedback as the Live View tab.

How it works
------------
  * A reader thread drains the SpaceMouse HID reports as fast as they arrive
    and keeps only the newest state. (Reading once per control tick would
    let a backlog build up and the platform would lag behind the puck.)
  * The control loop (worker thread, 80 Hz like the trajectory loop) turns
    puck deflection into a pose VELOCITY:
        deadband/expo  ->  per-axis v_max  ->  rate limit (a_max)
        ->  pose box (with braking)  ->  leg-length limits / leg speed cap
    Letting go of the puck ramps the platform to a stop where it is.
  * Leg speeds are a finite difference of the IK, (L(pose_next) - L(pose)) / DT,
    instead of SPIK.velocity(), so the commanded leg motion matches the pose
    being tracked exactly (SPIK.velocity() uses a fixed centroid and treats
    Euler-angle rates as angular velocity -- fine for short scripted moves,
    drifts during free jogging).
  * A MOTOR packet is sent EVERY tick, zeros included. The firmware holds the
    last speed until told otherwise and has no host timeout, so silence is
    never used to mean "stop".
  * The pose is open-loop: it's integrated from what was commanded, using
    the measured time each command was actually active, and saved to
    last_pose.json on exit (same file/format as the Live View run).

Safety
------
  * Starts DISARMED. Left SpaceMouse button (configurable) toggles arm, as
    does the checkbox / Escape key (Escape only ever disarms).
  * Right button held = fine mode (fine_factor x speed).
  * Stop ramps down at a_max, then sends zeros + OFF.
  * If the SpaceMouse stops reporting while deflected (unplugged, driver
    hiccup) for longer than input_timeout, the input is treated as zero.
    If reading fails outright, the run ramps down and stops.

Settings are editable while running (Apply takes effect on the next tick)
and are saved to spacemouse_settings.json next to this file.
"""

import collections
import copy
import json
import math
import os
import queue
import struct
import sys
import threading
import time
import warnings
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import theme
try:
    from enc_link import EncoderFault
except Exception:                      # encoders not installed
    class EncoderFault(Exception):
        pass

AXES = ['X1', 'X2', 'X3', 'R1', 'R2', 'R3']
UNITS = ['mm', 'mm', 'mm', 'rad', 'rad', 'rad']
SOURCES = ['x', 'y', 'z', 'roll', 'pitch', 'yaw']
LEG_COLORS = ['red', 'blue', 'green', 'orange', 'gold', 'black']
STEP_CAP = 2 ** 14 - 1          # 14-bit speed field in the MOTOR packet
FIRMWARE_MIN_SPS = 11           # firmware stops a motor below this step rate
PLOT_WINDOW_S = 10.0
LEG_EXT_MIN, LEG_EXT_MAX = 0.0, 70.0      # mm from home; home = fully retracted
OLD_PLACEHOLDER_EXT = (-40.0, 40.0)       # the early default, replaced on load

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'spacemouse_settings.json')


def _default_settings():
    axes = []
    for i, src in enumerate(SOURCES):
        if i < 3:   # translation, mm
            axes.append({'source': src, 'sign': 1, 'v_max': 15.0, 'a_max': 60.0,
                         'min': -70.0, 'max': 70.0})
        else:       # rotation, rad
            axes.append({'source': src, 'sign': 1, 'v_max': 0.15, 'a_max': 0.6,
                         'min': -0.3, 'max': 0.3})
    return {
        'axes': axes,
        # Leg extension limits, mm, relative to the leg length at pose 0.
        # Home (pose 0) is fully retracted, so nothing below 0; 70 mm stroke.
        'legs': [{'ext_min': LEG_EXT_MIN, 'ext_max': LEG_EXT_MAX} for _ in range(6)],
        'leg_v_max': 60.0,      # mm/s, per leg (hard cap: STEP_CAP / FACTOR)
        'leg_a_max': 150.0,     # mm/s^2, braking when approaching a leg limit
        'deadband': 0.08,       # normalised puck deflection
        'expo': 0.3,            # 0 = linear, 1 = cubic response
        'fine_factor': 0.25,
        'arm_button': 0,
        'fine_button': 1,
        'input_timeout': 0.3,   # s; 0 disables the stale-input check
    }


def load_settings():
    s = _default_settings()
    try:
        with open(SETTINGS_FILE) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return s
    # Merge field by field so an older/partial file can't break anything.
    for k, v in saved.items():
        if k == 'axes' and isinstance(v, list):
            for i, ax in enumerate(v[:6]):
                if isinstance(ax, dict):
                    s['axes'][i].update({kk: ax[kk] for kk in s['axes'][i] if kk in ax})
        elif k == 'legs' and isinstance(v, list):
            # an untouched copy of the old +-40 placeholder is replaced by the real stroke
            if all(isinstance(lg, dict) and (lg.get('ext_min'), lg.get('ext_max'))
                   == OLD_PLACEHOLDER_EXT for lg in v):
                continue
            for i, lg in enumerate(v[:6]):
                if isinstance(lg, dict):
                    s['legs'][i].update({kk: lg[kk] for kk in s['legs'][i] if kk in lg})
        elif k in s and not isinstance(s[k], (list, dict)):
            s[k] = v
    return s


def save_settings(s):
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(s, f, indent=2)


def _shape(u, deadband, expo):
    """Deadband (rescaled so output still starts at 0) + expo curve."""
    u = max(-1.0, min(1.0, u))
    a = abs(u)
    if a <= deadband:
        return 0.0
    a = (a - deadband) / (1.0 - deadband)
    a = (1.0 - expo) * a + expo * a ** 3
    return math.copysign(a, u)


# ----------------------------------------------------------------------
# SpaceMouse reader thread
# ----------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))

# pyspacemouse 2.x warns that its default (legacy) axis convention is
# deprecated. Harmless here: signs/mapping are set per axis in the tab.
warnings.filterwarnings('ignore', message='AxisConvention.LEGACY', category=DeprecationWarning)
_dll_dirs_added = False


def _import_pyspacemouse():
    """Import pyspacemouse, letting Windows find hidapi.dll next to this file.

    pyspacemouse -> easyhid loads the hidapi C library at import time. On
    Windows it tries 'hidapi.dll' via the normal DLL search, then searches
    PATH; if both miss it calls dlopen(None), which fails with the cryptic
    "dlopen(None) cannot work on Windows". Adding this folder (and ./lib) to
    PATH for this process means a hidapi.dll dropped next to app.py is found,
    with no system-wide install. A failed import isn't cached, so after
    adding the DLL, pressing Start again works without restarting the app.
    """
    global _dll_dirs_added
    if sys.platform == 'win32' and not _dll_dirs_added:
        for d in (_HERE, os.path.join(_HERE, 'lib')):
            if os.path.isdir(d):
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
                try:
                    os.add_dll_directory(d)
                except (OSError, AttributeError):
                    pass
        _dll_dirs_added = True
    try:
        import pyspacemouse
    except ModuleNotFoundError as e:
        raise RuntimeError(f'{e} -- run: pip install pyspacemouse') from e
    except Exception as e:
        msg = str(e)
        if sys.platform == 'win32' and ('dlopen' in msg or 'hidapi' in msg.lower()):
            arch = 'x64' if struct.calcsize('P') == 8 else 'x86'
            raise RuntimeError(
                'hidapi.dll not found -- download hidapi-win.zip from '
                'github.com/libusb/hidapi/releases, copy its '
                f'{arch}\\hidapi.dll next to app.py, then press Start again') from e
        raise
    return pyspacemouse


MULTI_AXIS = (0x01, 0x08)   # HID usage page / usage of a 6-DOF controller


def _hid_desc(d):
    return (f"{d.product_string or 'HID'} [page 0x{d.usage_page:02x} usage 0x{d.usage:02x}"
            f" if{d.interface_number}]")


def _int16(lo, hi):
    v = lo | (hi << 8)
    return v - 65536 if v >= 32768 else v


def list_spacemouse_interfaces(psm):
    """(hid_entry, device_spec) for every HID entry whose VID/PID is a
    supported SpaceMouse, multi-axis-controller collections first."""
    from easyhid import Enumeration
    specs = {(s.vendor_id, s.product_id): s for s in psm.get_device_specs().values()}
    found = [(d, specs[(d.vendor_id, d.product_id)]) for d in Enumeration().find()
             if (d.vendor_id, d.product_id) in specs]

    def rank(pair):
        d = pair[0]
        page_usage = (getattr(d, 'usage_page', 0), getattr(d, 'usage', 0))
        if page_usage == MULTI_AXIS:
            return 0
        return 1 if page_usage[0] == 0x01 else 2
    return sorted(found, key=rank)


class SpaceMouseReader:
    """Reads the SpaceMouse straight through hidapi (easyhid) on its own
    thread; snapshot() returns the newest state.

    This is deliberately the same method as hid_dump.py, which is what got
    data out of the 3Dconnexion Universal Receiver on Windows when
    pyspacemouse's own open/read (one interface, 13-byte reads) got nothing:
    EVERY HID interface of the device is opened and drained with
    non-blocking 64-byte reads. Only interfaces on the Generic Desktop usage
    page (0x01) are decoded -- the vendor channels are just held open and
    drained, never interpreted -- using pyspacemouse's device table
    (devices.toml) for the byte layout. pyspacemouse 1.x, which has no
    device-table API, falls back to its own open()/read().
    """

    def __init__(self):
        psm = _import_pyspacemouse()   # here so the app runs without it
        self._lock = threading.Lock()
        self._axes = {k: 0.0 for k in SOURCES}
        self._buttons = []
        self._last_report = time.perf_counter()
        self.reports = 0        # decoded HID reports received so far
        self.error = None
        self.spec = None
        self._stop = threading.Event()
        self._handles = []
        self._legacy = None

        if hasattr(psm, 'get_device_specs'):
            self._open_raw(psm)
        else:                                   # pyspacemouse 1.x
            dev = psm.open()
            if not dev:
                raise RuntimeError('pyspacemouse.open() found no SpaceMouse')
            read = dev.read if hasattr(dev, 'read') else psm.read
            close = getattr(dev, 'close', None) or getattr(psm, 'close', lambda: None)
            self._legacy = (read, close)
            self.name = 'SpaceMouse (pyspacemouse 1.x)'
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open_raw(self, psm):
        found = list_spacemouse_interfaces(psm)
        if not found:
            raise RuntimeError('no SpaceMouse found -- check the USB cable / receiver')
        errors = []
        for d, spec in found:
            try:
                d.open()
            except Exception as e:
                errors.append(f'{_hid_desc(d)}: {e}')
                continue
            self._handles.append({'dev': d, 'spec': spec, 'dead': False,
                                  'decode': getattr(d, 'usage_page', 0) == 0x01})
        decoders = [h for h in self._handles if h['decode']]
        if not decoders:
            self._close_handles()
            raise RuntimeError('could not open the SpaceMouse 6-DOF interface ('
                               + ('; '.join(errors) or 'none found') + ')')
        self.spec = decoders[0]['spec']
        self._buttons = [0] * len(self.spec.button_specs)
        self.name = _hid_desc(decoders[0]['dev'])

    @staticmethod
    def _decode(data, spec, axes, buttons):
        rid = data[0]
        hit = False
        for name, m in spec.mappings.items():
            if rid == m.channel and m.byte1 < len(data) and m.byte2 < len(data):
                axes[name] = m.scale * _int16(data[m.byte1], data[m.byte2]) / spec.axis_scale
                hit = True
        for i, b in enumerate(spec.button_specs):
            if (b.channel is not None and rid == b.channel
                    and b.byte < len(data) and i < len(buttons)):
                buttons[i] = 1 if data[b.byte] & (1 << b.bit) else 0
                hit = True
        return hit

    def _run(self):
        if self._legacy:
            return self._run_legacy()
        try:
            while not self._stop.is_set():
                got = False
                for h in self._handles:
                    if h['dead']:
                        continue
                    try:
                        data = h['dev'].read(64, timeout=0)
                    except Exception as e:
                        h['dead'] = True    # the vendor channels fail like this: harmless
                        h['err'] = e
                        continue
                    if not data or not h['decode']:
                        continue
                    with self._lock:
                        axes, buttons = dict(self._axes), list(self._buttons)
                    if self._decode(data, h['spec'], axes, buttons):
                        got = True
                        with self._lock:
                            self._axes, self._buttons = axes, buttons
                            self._last_report = time.perf_counter()
                            self.reports += 1
                if not any(h['decode'] and not h['dead'] for h in self._handles):
                    errs = [str(h.get('err')) for h in self._handles if h['decode']]
                    raise RuntimeError('6-DOF interface stopped responding (unplugged?) '
                                       + '; '.join(errs))
                if not got:
                    time.sleep(0.001)
        except Exception as e:
            self.error = e

    def _run_legacy(self):
        read = self._legacy[0]
        last_stamp = None
        try:
            while not self._stop.is_set():
                st = read()
                stamp = getattr(st, 't', None)
                if stamp is not None and stamp >= 0 and stamp != last_stamp:
                    last_stamp = stamp
                    axes = {k: float(getattr(st, k, 0.0)) for k in SOURCES}
                    buttons = list(getattr(st, 'buttons', []) or [])
                    with self._lock:
                        self._axes, self._buttons = axes, buttons
                        self._last_report = time.perf_counter()
                        self.reports += 1
                else:
                    time.sleep(0.001)
        except Exception as e:
            self.error = e

    def snapshot(self):
        with self._lock:
            return dict(self._axes), list(self._buttons), \
                time.perf_counter() - self._last_report

    def _close_handles(self):
        for h in self._handles:
            try:
                h['dev'].close()
            except Exception:
                pass
        self._handles = []

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.5)
        if self._legacy:
            try:
                self._legacy[1]()
            except Exception:
                pass
        else:
            self._close_handles()


# ----------------------------------------------------------------------
# The tab
# ----------------------------------------------------------------------
class SpaceMousePanel(ttk.Frame):
    def __init__(self, master, legs_fn, home_legs, make_serial, factor, dt,
                 pose_file='last_pose.json', on_run_state=None, on_reset_pose=None,
                 on_return_zero=None, before_start=None):
        """
        legs_fn(pose)  : pose [X1,X2,X3,R1,R2,R3] -> np.array of 6 leg lengths (IK)
        home_legs      : leg lengths at pose 0 (extension limits are relative to this)
        make_serial()  : returns a COMMAND.Command (opens the port) or a
                         dry_serial.DryCommand; may raise if the port is missing
        pose_file      : path, or a callable returning the path (dry run uses
                         its own file), read at Start and written at the end
        factor         : leg mm/s -> steps/s (app.FACTOR)
        dt             : control period, s (app.DT)
        """
        super().__init__(master)
        self.legs_fn = legs_fn
        self.home_legs = np.asarray(home_legs, dtype=float)
        self.make_serial = make_serial
        self.factor = factor
        self.dt = dt
        self.pose_file = pose_file
        self.on_run_state = on_run_state
        self.on_reset_pose = on_reset_pose
        self.on_return_zero = on_return_zero
        self.before_start = before_start    # -> False cancels the start (encoder check)

        self.settings = load_settings()   # replaced atomically on Apply

        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.armed = threading.Event()
        self._worker = None
        self._running = False

        n = int(PLOT_WINDOW_S / dt) + 1
        self.t = collections.deque(maxlen=n)
        self.ext = [collections.deque(maxlen=n) for _ in range(6)]
        self.lvel = [collections.deque(maxlen=n) for _ in range(6)]

        self._build_controls()
        self._build_settings()
        self._build_plot()
        self._load_settings_into_widgets(self.settings)
        self._draw_limit_lines()

        self.winfo_toplevel().bind_all('<Escape>', lambda e: self._disarm(), add='+')

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_controls(self):
        bar = ttk.Frame(self)
        bar.pack(side=tk.TOP, fill=tk.X)
        self.start_btn = ttk.Button(bar, text='Start', style='Accent.TButton',
                                    command=self._on_start)
        self.start_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.stop_btn = ttk.Button(bar, text='Stop', style='Danger.TButton',
                                   command=self._on_stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4, pady=4)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)

        self.arm_var = tk.BooleanVar(value=False)
        self.arm_chk = ttk.Checkbutton(bar, text='Armed', variable=self.arm_var,
                                       command=self._on_arm_check, state=tk.DISABLED)
        self.arm_chk.pack(side=tk.LEFT)
        self.arm_lbl = tk.Label(bar, text=' DISARMED ', fg='white', bg='#6b7280',
                                font=('TkDefaultFont', 9, 'bold'))
        self.arm_lbl.pack(side=tk.LEFT, padx=6)
        self.fine_lbl = ttk.Label(bar, text='', foreground=theme.ACCENT)
        self.fine_lbl.pack(side=tk.LEFT, padx=4)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)
        # Clickable while jogging too: the app stops the jog, then homes.
        self.home_btn = ttk.Button(bar, text='Return to 0',
                                   command=lambda: self.on_return_zero and self.on_return_zero())
        self.home_btn.pack(side=tk.LEFT, padx=4)
        self.reset_btn = ttk.Button(bar, text='Reset Pose to 0', style='Danger.TButton',
                                    command=lambda: self.on_reset_pose and self.on_reset_pose())
        self.reset_btn.pack(side=tk.LEFT, padx=4)

        self.status = tk.StringVar(value='idle -- Start opens the SpaceMouse + serial, disarmed')
        ttk.Label(bar, textvariable=self.status, anchor='w').pack(side=tk.LEFT, padx=12)

    def _build_settings(self):
        body = ttk.Frame(self)
        body.pack(side=tk.TOP, fill=tk.X, padx=8)

        # -- per-axis ----------------------------------------------------
        axf = ttk.LabelFrame(body, text='Axes (X: mm, mm/s, mm/s²   R: rad, rad/s, rad/s²)',
                             padding=6)
        axf.grid(row=0, column=0, sticky='nw', padx=4, pady=4)
        heads = ['Axis', 'Input', 'Invert', 'v_max', 'a_max', 'min', 'max', 'Pose', 'Input']
        for c, h in enumerate(heads):
            ttk.Label(axf, text=h, foreground=theme.TEXT_MUTED).grid(row=0, column=c, padx=3)
        self.ax_widgets = []
        for i, name in enumerate(AXES):
            r = i + 1
            ttk.Label(axf, text=name, font=('TkDefaultFont', 9, 'bold')).grid(row=r, column=0)
            src = tk.StringVar()
            ttk.Combobox(axf, textvariable=src, values=SOURCES, width=6,
                         state='readonly').grid(row=r, column=1, padx=2, pady=1)
            inv = tk.BooleanVar()
            ttk.Checkbutton(axf, variable=inv).grid(row=r, column=2)
            entries = {}
            for c, key in enumerate(('v_max', 'a_max', 'min', 'max'), start=3):
                var = tk.StringVar()
                ttk.Entry(axf, textvariable=var, width=7, justify=tk.RIGHT).grid(
                    row=r, column=c, padx=2, pady=1)
                entries[key] = var
            pose_lbl = ttk.Label(axf, text='--', width=16, anchor='e')
            pose_lbl.grid(row=r, column=7, padx=4)
            bar = tk.Canvas(axf, width=90, height=12, bg='white', highlightthickness=1,
                            highlightbackground=theme.PLOT_SPINE)
            bar.grid(row=r, column=8, padx=4)
            bar.create_line(45, 0, 45, 12, fill=theme.PLOT_SPINE)
            fill = bar.create_rectangle(45, 2, 45, 11, fill=theme.ACCENT, width=0)
            self.ax_widgets.append({'src': src, 'inv': inv, 'entries': entries,
                                    'pose_lbl': pose_lbl, 'bar': bar, 'fill': fill})

        # -- per-leg -----------------------------------------------------
        lgf = ttk.LabelFrame(body, text='Leg extension limits (mm from home)', padding=6)
        lgf.grid(row=0, column=1, sticky='nw', padx=4, pady=4)
        for c, h in enumerate(['Leg', 'min', 'max', 'Now']):
            ttk.Label(lgf, text=h, foreground=theme.TEXT_MUTED).grid(row=0, column=c, padx=3)
        self.leg_widgets = []
        for i in range(6):
            r = i + 1
            ttk.Label(lgf, text=f'Leg{i + 1}', foreground=LEG_COLORS[i] if i != 4 else '#b59400',
                      font=('TkDefaultFont', 9, 'bold')).grid(row=r, column=0)
            vmin, vmax = tk.StringVar(), tk.StringVar()
            ttk.Entry(lgf, textvariable=vmin, width=7, justify=tk.RIGHT).grid(row=r, column=1, padx=2, pady=1)
            ttk.Entry(lgf, textvariable=vmax, width=7, justify=tk.RIGHT).grid(row=r, column=2, padx=2, pady=1)
            now = ttk.Label(lgf, text='--', width=8, anchor='e')
            now.grid(row=r, column=3, padx=4)
            self.leg_widgets.append({'min': vmin, 'max': vmax, 'now': now})
        ttk.Label(lgf, text=f'home length {self.home_legs.mean():.2f} mm',
                  foreground=theme.TEXT_MUTED, font=('TkDefaultFont', 7)).grid(
            row=7, column=0, columnspan=4, pady=(4, 0))

        # -- general -----------------------------------------------------
        gf = ttk.LabelFrame(body, text='General', padding=6)
        gf.grid(row=1, column=0, sticky='nw', padx=4, pady=(0, 4))
        self.gen_vars = {}
        cap = STEP_CAP / self.factor
        fields = [('leg_v_max', f'leg v_max mm/s (≤{cap:.0f})'),
                  ('deadband', 'deadband (0-0.9)'),
                  ('fine_factor', 'fine factor'),
                  ('fine_button', 'fine button #'),
                  ('leg_a_max', 'leg a_max mm/s²'),
                  ('expo', 'expo (0-1)'),
                  ('arm_button', 'arm button #'),
                  ('input_timeout', 'input timeout s (0=off)')]
        for n, (key, label) in enumerate(fields):
            r, c = n % 4, (n // 4) * 2
            ttk.Label(gf, text=label).grid(row=r, column=c, sticky='w', padx=(12 if c else 0, 0))
            var = tk.StringVar()
            ttk.Entry(gf, textvariable=var, width=7, justify=tk.RIGHT).grid(
                row=r, column=c + 1, padx=4, pady=1)
            self.gen_vars[key] = var

        btns = ttk.Frame(body)
        btns.grid(row=1, column=1, sticky='nw', padx=4, pady=(10, 4))
        ttk.Button(btns, text='Apply', style='Accent.TButton', command=self._on_apply).pack(side=tk.LEFT)
        ttk.Button(btns, text='Revert', command=lambda: self._load_settings_into_widgets(
            self.settings)).pack(side=tk.LEFT, padx=4)
        self.apply_note = ttk.Label(btns, text='', foreground=theme.TEXT_MUTED)
        self.apply_note.pack(side=tk.LEFT, padx=6)

    def _build_plot(self):
        self.fig = Figure(figsize=(11, 3.6), dpi=100)
        self.fig.patch.set_facecolor(theme.BG)
        self.ax_pos = self.fig.add_subplot(1, 2, 1)
        self.ax_vel = self.fig.add_subplot(1, 2, 2)
        self.ax_pos.set_title('Leg Extension (mm from home)')
        self.ax_vel.set_title('Leg Velocity (mm/s)')
        for ax in (self.ax_pos, self.ax_vel):
            ax.set_xlabel('t [s]')
            ax.set_facecolor('white')
            ax.grid(True, color=theme.PLOT_GRID, linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_color(theme.PLOT_SPINE)
            ax.tick_params(colors=theme.TEXT_MUTED, labelsize=8)
            ax.set_xlim(0, PLOT_WINDOW_S)
        labels = [f'Leg{i + 1}' for i in range(6)]
        self.pos_lines = [self.ax_pos.plot([], [], color=LEG_COLORS[i], label=labels[i])[0]
                          for i in range(6)]
        self.vel_lines = [self.ax_vel.plot([], [], color=LEG_COLORS[i], label=labels[i])[0]
                          for i in range(6)]
        self.ax_pos.legend(loc='upper right', fontsize=8, frameon=False)
        self.ax_vel.legend(loc='upper right', fontsize=8, frameon=False)
        self.fig.tight_layout()
        self._limit_lines = []

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        tb = ttk.Frame(self)
        tb.pack(side=tk.TOP, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb)

    def _draw_limit_lines(self):
        for ln in self._limit_lines:
            ln.remove()
        self._limit_lines = []
        for i, lg in enumerate(self.settings['legs']):
            for key in ('ext_min', 'ext_max'):
                self._limit_lines.append(self.ax_pos.axhline(
                    lg[key], color=LEG_COLORS[i], linestyle='--', linewidth=0.8, alpha=0.5))
        self.ax_pos.relim()
        self.ax_pos.autoscale_view(scalex=False)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Settings <-> widgets
    # ------------------------------------------------------------------
    def _load_settings_into_widgets(self, s):
        for w, ax in zip(self.ax_widgets, s['axes']):
            w['src'].set(ax['source'])
            w['inv'].set(ax['sign'] < 0)
            for key, var in w['entries'].items():
                var.set(f'{ax[key]:g}')
        for w, lg in zip(self.leg_widgets, s['legs']):
            w['min'].set(f"{lg['ext_min']:g}")
            w['max'].set(f"{lg['ext_max']:g}")
        for key, var in self.gen_vars.items():
            var.set(f'{s[key]:g}')
        self.apply_note.config(text='')

    def _parse_widgets(self):
        """Returns a new settings dict, or raises ValueError with a message."""
        s = copy.deepcopy(self.settings)
        for i, (w, ax) in enumerate(zip(self.ax_widgets, s['axes'])):
            name = AXES[i]
            ax['source'] = w['src'].get()
            if ax['source'] not in SOURCES:
                raise ValueError(f'{name}: pick an input')
            ax['sign'] = -1 if w['inv'].get() else 1
            for key, var in w['entries'].items():
                try:
                    ax[key] = float(var.get())
                except ValueError:
                    raise ValueError(f'{name} {key}: not a number')
            if ax['v_max'] <= 0 or ax['a_max'] <= 0:
                raise ValueError(f'{name}: v_max and a_max must be positive')
            if ax['min'] >= ax['max']:
                raise ValueError(f'{name}: min must be below max')
        for i, (w, lg) in enumerate(zip(self.leg_widgets, s['legs'])):
            try:
                lg['ext_min'] = float(w['min'].get())
                lg['ext_max'] = float(w['max'].get())
            except ValueError:
                raise ValueError(f'Leg{i + 1}: not a number')
            if lg['ext_min'] >= lg['ext_max']:
                raise ValueError(f'Leg{i + 1}: min must be below max')
        for key, var in self.gen_vars.items():
            try:
                v = float(var.get())
            except ValueError:
                raise ValueError(f'{key}: not a number')
            s[key] = int(v) if key in ('arm_button', 'fine_button') else v
        cap = STEP_CAP / self.factor
        if not 0 < s['leg_v_max'] <= cap:
            raise ValueError(f'leg v_max must be in (0, {cap:.1f}] (14-bit step-rate cap)')
        if s['leg_a_max'] <= 0:
            raise ValueError('leg a_max must be positive')
        if not 0 <= s['deadband'] < 0.9:
            raise ValueError('deadband must be in [0, 0.9)')
        if not 0 <= s['expo'] <= 1:
            raise ValueError('expo must be in [0, 1]')
        if not 0 < s['fine_factor'] <= 1:
            raise ValueError('fine factor must be in (0, 1]')
        if s['input_timeout'] < 0:
            raise ValueError('input timeout must be >= 0')
        return s

    def _on_apply(self):
        try:
            s = self._parse_widgets()
        except ValueError as e:
            messagebox.showerror('Invalid setting', str(e))
            return
        self.settings = s            # the worker picks this up on its next tick
        try:
            save_settings(s)
            self.apply_note.config(text='Applied + saved.')
        except OSError as e:
            self.apply_note.config(text=f'Applied (save failed: {e})')
        self._draw_limit_lines()

    # ------------------------------------------------------------------
    # Run control (GUI thread)
    # ------------------------------------------------------------------
    def set_start_enabled(self, enabled):
        """Called by the app to interlock with the Live View run."""
        if not self._running:
            state = tk.NORMAL if enabled else tk.DISABLED
            self.start_btn.config(state=state)
            self.reset_btn.config(state=state)
            self.home_btn.config(state=state)

    @property
    def running(self):
        return self._running

    def _on_start(self):
        if self._worker is not None and self._worker.is_alive():
            return
        if self.before_start and not self.before_start():
            return
        self.stop_event.clear()
        self.armed.clear()
        self.arm_var.set(False)
        self.t.clear()
        for d in self.ext + self.lvel:
            d.clear()
        self._running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.reset_btn.config(state=tk.DISABLED)
        self.arm_chk.config(state=tk.NORMAL)
        self.status.set('starting...')
        if self.on_run_state:
            self.on_run_state('running')
        self._worker = threading.Thread(target=self._control_loop, daemon=True)
        self._worker.start()
        self.after(50, self._drain_queue)

    def _on_stop(self):
        self.stop_event.set()
        self._disarm()
        self.stop_btn.config(state=tk.DISABLED)
        self.status.set('stopping (ramping down)...')

    def _on_arm_check(self):
        if self.arm_var.get():
            self.armed.set()
        else:
            self.armed.clear()

    def _disarm(self):
        self.armed.clear()
        self.arm_var.set(False)

    def _drain_queue(self):
        last = None
        finished = False
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'data':
                    last = payload
                    self.t.append(payload['t'])
                    for i in range(6):
                        self.ext[i].append(payload['ext'][i])
                        self.lvel[i].append(payload['lvel'][i])
                elif kind == 'status':
                    self.status.set(payload)
                elif kind == 'done':
                    finished = True
        except queue.Empty:
            pass

        # arm indicator follows the Event (the device button toggles it too)
        armed = self.armed.is_set()
        if self.arm_var.get() != armed:
            self.arm_var.set(armed)
        self.arm_lbl.config(text=' ARMED ' if armed else ' DISARMED ',
                            bg=theme.DANGER if armed else '#6b7280')

        if last is not None:
            self._update_readouts(last)
            self._redraw()

        if finished:
            self._running = False
            self._disarm()
            self.arm_lbl.config(text=' DISARMED ', bg='#6b7280')
            self.fine_lbl.config(text='')
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.reset_btn.config(state=tk.NORMAL)
            self.arm_chk.config(state=tk.DISABLED)
            if self.on_run_state:
                self.on_run_state('idle')
        else:
            self.after(50, self._drain_queue)

    def _update_readouts(self, d):
        for i, w in enumerate(self.ax_widgets):
            val = d['pose'][i]
            txt = f'{val:8.2f} mm' if i < 3 else f'{val:7.4f} rad ({math.degrees(val):5.1f}°)'
            w['pose_lbl'].config(text=txt,
                                 foreground=theme.DANGER if d['box_hit'][i] else '')
            u = max(-1.0, min(1.0, d['inputs'][i]))
            x = 45 + u * 44
            w['bar'].coords(w['fill'], min(45, x), 2, max(45, x), 11)
        for i, w in enumerate(self.leg_widgets):
            w['now'].config(text=f"{d['ext'][i]:7.2f}",
                            foreground=theme.DANGER if d['leg_hit'][i] else '')
        self.fine_lbl.config(text='FINE' if d['fine'] else '')

    def _redraw(self):
        t = list(self.t)
        for i in range(6):
            self.pos_lines[i].set_data(t, list(self.ext[i]))
            self.vel_lines[i].set_data(t, list(self.lvel[i]))
        if t:
            hi = max(PLOT_WINDOW_S, t[-1])
            for ax in (self.ax_pos, self.ax_vel):
                ax.set_xlim(hi - PLOT_WINDOW_S, hi)
        for ax in (self.ax_pos, self.ax_vel):
            ax.relim()
            ax.autoscale_view(scalex=False)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Control loop (WORKER thread) -- only talks to the GUI via self.q
    # ------------------------------------------------------------------
    def _status(self, msg):
        self.q.put(('status', msg))

    def _control_loop(self):
        dt = self.dt
        reader = None
        ser = None
        self._track = None
        self._note = ''     # carried into the final status line
        pose_file = self.pose_file() if callable(self.pose_file) else self.pose_file
        try:
            try:
                with open(pose_file) as f:
                    pose = np.array(json.load(f), dtype=float)
                if pose.shape != (6,):
                    raise ValueError('expected 6 values')
            except (OSError, ValueError) as e:
                self._status(f"can't read {pose_file} ({e}) -- use Reset Pose to 0 first")
                return
            try:
                reader = SpaceMouseReader()
            except Exception as e:
                self._status(f'SpaceMouse: {e}')
                return
            try:
                ser = self.make_serial()
            except Exception as e:
                self._status(f'serial: {e} -- tick "Dry run" to test without hardware')
                return
            try:
                ser.ON()
            except Exception as e:
                self._status(f'serial: {e} -- tick "Dry run" to test without hardware')
                self._close_port(ser)
                ser = None
                return
            self._track = (pose.copy(), np.zeros(6), None)
            dry = ' [DRY RUN]' if getattr(ser, 'dry', False) else ''
            self._status(f'{reader.name} connected{dry} -- arm with SpaceMouse button '
                         f'{self.settings["arm_button"]} or the checkbox, Esc disarms')
            self._run(reader, ser, dt)
        except EncoderFault as e:
            self._note = f'ENCODER FAULT: {e} -- motors stopped'
            self._status(self._note)
        except OSError as e:     # pyserial's SerialException is an OSError
            self._note = f'serial error mid-run ({e}) -- motors may still be running!'
            self._status(self._note)
        except Exception as e:
            self._note = f'error: {e!r}'
            self._status(self._note)
        finally:
            final_pose = None
            if ser is not None:
                # Each step on its own: a dead port must not skip the rest.
                try:
                    ser.pack_on([0] * 6); ser.pack_dir([0] * 6); ser.pack_speed([0] * 6)
                    ser.MOTOR()
                except Exception:
                    pass
                if self._track is not None:
                    final_pose = self._pose_at(time.perf_counter())
                try:
                    ser.OFF()
                except Exception:
                    pass
                self._close_port(ser)
            if reader is not None:
                reader.close()
            if final_pose is not None:
                summary = ser.summary() if getattr(ser, 'dry', False) else ''
                try:
                    with open(pose_file, 'w') as f:
                        json.dump([float(x) for x in final_pose], f)
                    msg = f'stopped, pose saved to {pose_file}'
                except OSError as e:
                    msg = f'stopped -- could not save pose: {e}'
                parts = [x for x in (self._note, msg, summary) if x]
                self._status(' -- '.join(parts))
            self.q.put(('done', None))

    @staticmethod
    def _close_port(ser):
        try:
            ser.ser.close()
        except Exception:
            pass

    # Open-loop pose bookkeeping. pose_c is the pose at the moment the last
    # packet went out (t_sent); that packet's speeds stay active until the
    # NEXT packet, so the pose at any time t is pose_c + v_sent * (t - t_sent).
    # Committing only at send time means every second the motors spend
    # running -- including the compute time inside each tick -- is counted.
    def _pose_at(self, t):
        pose_c, v_sent, t_sent = self._track
        if t_sent is None:
            return pose_c.copy()
        return pose_c + v_sent * (t - t_sent)

    def _run(self, reader, ser, dt):
        v_cmd = np.zeros(6)         # commanded pose velocity (after shaping/limits)
        # Leg tracking (as in Waves / Return to 0): L_est is where the legs
        # are from the step rates actually sent and how long each ran. Each
        # tick asks for the speed that takes L_est to the next planned point,
        # and with closed loop on the encoders nudge L_est to the truth.
        L_est = np.array(self.legs_fn(self._track[0]), float)
        rate = np.zeros(6)
        t_rate = None
        check = getattr(ser, 'enc_check', None)
        prev_arm_btn = 0
        stop_since = None
        t0 = time.perf_counter()
        next_tick = t0
        warned_reply = False
        no_data_warned = False

        while True:
            now = time.perf_counter()

            # 1. Where the platform is now (open loop, see _pose_at)
            pose = self._pose_at(now)

            s = self.settings
            axes_cfg = s['axes']
            v_max = np.array([a['v_max'] for a in axes_cfg])
            a_max = np.array([a['a_max'] for a in axes_cfg])
            p_min = np.array([a['min'] for a in axes_cfg])
            p_max = np.array([a['max'] for a in axes_cfg])
            L_min = self.home_legs + np.array([lg['ext_min'] for lg in s['legs']])
            L_max = self.home_legs + np.array([lg['ext_max'] for lg in s['legs']])

            # 2. Input
            if reader.error is not None and not self.stop_event.is_set():
                self._note = f'SpaceMouse read failed ({reader.error})'
                self._status(self._note + ' -- ramping down')
                self.stop_event.set()
                self.armed.clear()
            raw, buttons, age = reader.snapshot()

            # A SpaceMouse only reports when touched, so silence is normal at
            # rest -- but none at all for a while usually means a sleeping
            # puck or a receiver that isn't forwarding (replug it).
            if reader.reports == 0 and now - t0 > 3.0 and not no_data_warned:
                no_data_warned = True
                self._status('no SpaceMouse data yet -- move the puck to wake it; '
                             'if the Input bars never move, unplug/replug the receiver')
            elif reader.reports and no_data_warned:
                no_data_warned = False
                self._status('SpaceMouse data OK')

            def btn(idx):
                return 1 if 0 <= idx < len(buttons) and buttons[idx] else 0

            arm_btn = btn(s['arm_button'])
            if arm_btn and not prev_arm_btn and not self.stop_event.is_set():
                if self.armed.is_set():
                    self.armed.clear()
                else:
                    self.armed.set()
            prev_arm_btn = arm_btn
            fine = bool(btn(s['fine_button']))

            stale = (s['input_timeout'] > 0 and age > s['input_timeout']
                     and any(abs(v) > 1e-3 for v in raw.values()))

            inputs = [_shape(raw[a['source']] * a['sign'], s['deadband'], s['expo'])
                      for a in axes_cfg]
            stopping = self.stop_event.is_set()
            live = self.armed.is_set() and not stopping and not stale
            gain = s['fine_factor'] if fine else 1.0
            v_tgt = np.array(inputs) * v_max * gain if live else np.zeros(6)

            # 3. Rate limit toward the target
            step = a_max * dt
            v_cmd = v_cmd + np.clip(v_tgt - v_cmd, -step, step)

            # 4. Pose box, braking so we arrive at the edge with ~0 velocity
            box_hit = [False] * 6
            for i in range(6):
                if v_cmd[i] > 0:
                    room = max(p_max[i] - pose[i], 0.0)
                    lim = min(math.sqrt(2 * a_max[i] * room), room / dt)
                    if v_cmd[i] > lim:
                        v_cmd[i] = lim
                        box_hit[i] = True
                elif v_cmd[i] < 0:
                    room = max(pose[i] - p_min[i], 0.0)
                    lim = min(math.sqrt(2 * a_max[i] * room), room / dt)
                    if -v_cmd[i] > lim:
                        v_cmd[i] = -lim
                        box_hit[i] = True

            # 5. Leg limits + leg speed cap: scale the whole twist down
            #    (bisection) until every leg is within its speed cap and
            #    can still brake before its extension limit.
            L_cur = self.legs_fn(pose)
            room_up = np.maximum(L_max - L_cur, 0.0)
            room_dn = np.maximum(L_cur - L_min, 0.0)
            allow_up = np.minimum(np.sqrt(2 * s['leg_a_max'] * room_up), room_up / dt)
            allow_dn = np.minimum(np.sqrt(2 * s['leg_a_max'] * room_dn), room_dn / dt)

            def leg_ok(L_next):
                dl = (L_next - L_cur) / dt
                return (np.all(np.abs(dl) <= s['leg_v_max'] + 1e-9)
                        and np.all(dl <= allow_up + 1e-9)
                        and np.all(-dl <= allow_dn + 1e-9))

            L_next = self.legs_fn(pose + v_cmd * dt)
            leg_hit = [False] * 6
            if not leg_ok(L_next):
                lo, hi = 0.0, 1.0
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    if leg_ok(self.legs_fn(pose + v_cmd * mid * dt)):
                        lo = mid
                    else:
                        hi = mid
                dl_full = (L_next - L_cur) / dt
                leg_hit = list((dl_full > allow_up + 1e-9) | (-dl_full > allow_dn + 1e-9))
                v_cmd = v_cmd * lo
                L_next = self.legs_fn(pose + v_cmd * dt)

            # 6. Leg speeds -> step rates; send every tick (zeros included)
            leg_vel = (L_next - L_cur) / dt
            t_new = time.perf_counter()
            if t_rate is not None:
                L_est = L_est + rate / self.factor * (t_new - t_rate)
            sps = np.clip(np.round((L_next - L_est) / dt * self.factor),
                          -STEP_CAP, STEP_CAP).astype(int)
            sps = np.where(np.abs(sps) >= FIRMWARE_MIN_SPS, sps, 0)
            speed = [abs(int(x)) for x in sps]
            ser.pack_on([1 if x != 0 else 0 for x in speed])
            ser.pack_dir([1 if x > 0 else 0 for x in sps])
            ser.pack_speed(speed)
            ser.MOTOR()
            rate[:] = sps
            t_rate = t_new
            self._track = (self._pose_at(t_new), v_cmd.copy(), t_new)
            if check:
                L_est = L_est + check(L_est)   # fault check; closed loop: correction

            # Drain the firmware's one-byte replies so they don't pile up;
            # 0xFF means it hit an exception.
            try:
                # with encoders on, a reader thread owns the port -- don't steal from it
                waiting = 0 if hasattr(ser, 'enc_check') else ser.ser.in_waiting
                if waiting:
                    reply = ser.ser.read(waiting)
                    if b'\xff' in reply and not warned_reply:
                        warned_reply = True
                        self._status(f'firmware reported an error: {reply[-60:]!r}')
            except Exception:
                pass

            self.q.put(('data', {
                't': now - t0,
                'ext': list(L_cur - self.home_legs),
                'lvel': list(leg_vel),
                'pose': list(pose),
                'inputs': [raw[a['source']] * a['sign'] for a in axes_cfg],
                'box_hit': box_hit,
                'leg_hit': leg_hit,
                'fine': fine and live,
            }))

            # 7. Stop: ramp down first, then leave (finally sends zeros + OFF)
            if stopping:
                if stop_since is None:
                    stop_since = now
                if np.all(np.abs(v_cmd) < 1e-9) or now - stop_since > 3.0:
                    return      # finally: zeros + OFF, pose saved

            # 8. Pace to dt (resync rather than burst if we fell behind)
            next_tick += dt
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -dt:
                next_tick = time.perf_counter()


# ----------------------------------------------------------------------
# Diagnostic:  python spacemouse_panel.py
# Lists the SpaceMouse HID interfaces and reads each for a few seconds.
# ----------------------------------------------------------------------
def _diagnose(seconds=6.0):
    psm = _import_pyspacemouse()
    print('pyspacemouse', getattr(psm, '__version__', '?'), '| python', sys.version.split()[0],
          f'({struct.calcsize("P") * 8}-bit)')
    if hasattr(psm, 'get_device_specs'):
        for d, spec in list_spacemouse_interfaces(psm):
            print(f'  {spec.name}: {_hid_desc(d)}  {d.path}')
    r = SpaceMouseReader()        # exactly what the app uses
    print(f'Reading via {r.name} for {seconds:g} s -- move the puck, press each button once')
    peak, seen = 0.0, set()
    t_end = time.time() + seconds
    while time.time() < t_end and r.error is None:
        axes, buttons, _ = r.snapshot()
        peak = max(peak, *(abs(v) for v in axes.values()))
        seen.update(i for i, v in enumerate(buttons) if v)
        time.sleep(0.01)
    r.close()
    if r.error is not None:
        print('  read error:', r.error)
    names = getattr(r.spec, 'button_names', ()) if r.spec else ()
    btns = ', '.join(f'#{i} ({names[i]})' if i < len(names) else f'#{i}' for i in sorted(seen))
    print(f'  {r.reports} reports, peak deflection {peak:.2f}, buttons pressed: {btns or "none"}')
    if r.reports and seen:
        print('  -> put those numbers in "arm button #" / "fine button #" on the SpaceMouse tab')


if __name__ == '__main__':
    try:
        _diagnose()
    except Exception as e:
        print('diagnose failed:', e)
