"""
wave_panel.py
"Waves" tab: live, seeded, Froude-scaled JONSWAP sea state with a constant
response factor per DoF (first-pass ship response). Generator: waves.py.

How a run works
---------------
  * Start reads the current pose (where you jogged to) and centres the waves
    on it. The whole repeat period is first run through the IK and checked
    against the leg limits (extension + speed from the SpaceMouse tab, which
    is the one place leg limits are set; leg acceleration from this tab).
  * The motion fades in over `ramp` seconds and loops seamlessly every
    repeat period, until Stop or the duration runs out.
  * Live while running: the response factors (Apply -- rechecked first and
    refused if they don't fit) and the master amplitude slider. Both glide to
    the new value over ~`ramp` seconds rather than jumping.
  * Stop fades the motion out and returns to the start pose; clicking it
    again ("Stop now") halts immediately.
  * Leg speeds come from the same leg-tracking scheme as Return to 0: an
    estimate of the actual leg lengths is integrated from the step rates sent
    and the real time each was active, and every tick commands what takes
    the legs to the next target. The legs end on the start pose's lengths.
"""

import collections
import copy
import json
import math
import os
import queue
import random
import threading
import time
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
import waves as W

STEP_CAP = 2 ** 14 - 1
MIN_SPS = 11                     # firmware ignores step rates below this
PLOT_WINDOW_S = 10.0
PREVIEW_S = 20.0
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'waves_settings.json')
POLAR_SIZE = 168
DOF_COLORS = ['#2563eb', '#16a34a', '#dc2626', '#2563eb', '#16a34a', '#dc2626']
BASE_TEXT = ['× drift along heading', '× drift across heading',
             '× surface elevation', '× wave slope',
             '× wave slope', '× slope (placeholder)']

SEA_FIELDS = [   # key, label, kind
    ('Hs', 'Hs  (m, full scale)', float),
    ('Tp', 'Tp  (s, full scale)', float),
    ('gamma', 'γ  peak enhancement', float),
    ('scale', 'λ  Froude scale  (1:λ)', float),
    ('heading_deg', 'heading  (deg vs bow)', float),
    ('seed', 'seed', int),
    ('w_lo', 'band low  (× ωp)', float),
    ('w_hi', 'band high  (× ωp)', float),
    ('repeat_s', 'repeat period  (s, model)', float),
    ('ramp_s', 'fade in/out  (s, model)', float),
    ('duration_s', 'duration  (s, 0 = until Stop)', float),
    ('leg_a_max', 'leg accel limit  (mm/s²)', float),
]


def default_settings():
    return {
        'Hs': 0.8, 'Tp': 10.0, 'gamma': 3.3, 'scale': 100.0, 'heading_deg': 30.0,
        'seed': 1, 'random_amp': False, 'w_lo': 0.5, 'w_hi': 2.5,
        'repeat_s': 600.0, 'ramp_s': 3.0, 'duration_s': 0.0,
        # Placeholder ship response, surge..yaw. All 1 (yaw 0) = rides the
        # surface like a small buoy. Replace with real values / RAOs later.
        'factors': [0.2, 0.2, 0.8, 0.3, 0.15, 0.0],
        # Unknown for this hardware -- tune on the bench (missed steps first
        # show up as drift, so check with Return to 0 after a run).
        'leg_a_max': 1000.0,
        # Centre of rotation, mm above the centroid of the upper joints
        # (negative = below, e.g. a ship's centre of gravity under the deck).
        # 0 = rotate about the joint plane, as the IK does on its own.
        'pivot_mm': 0.0,
        # Which way the bow points on the platform: 0 = +X1, 90 = +X2,
        # 180 = -X1, 270 = -X2. Factors and heading stay in the ship frame.
        'mount_deg': 0,
    }


def load_settings():
    s = default_settings()
    try:
        with open(SETTINGS_FILE) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return s
    for k, v in saved.items():
        if k == 'factors' and isinstance(v, list) and len(v) == 6:
            s[k] = [float(x) for x in v]
        elif k in s and not isinstance(s[k], list):
            s[k] = v
    return s


class WavePanel(ttk.Frame):
    def __init__(self, master, platform, legs_fn, make_serial, factor, dt,
                 pose_file='last_pose.json', limits_fn=None, on_run_state=None,
                 before_start=None):
        """
        platform    : SPIK.StewartPlatform (geometry for the vectorised IK check)
        legs_fn     : pose -> 6 leg lengths (the app's IK, used live)
        make_serial : -> Command / DryCommand, may raise
        pose_file   : path or callable returning it
        limits_fn   : -> {'L_min', 'L_max', 'leg_v_max'} (from the SpaceMouse tab)
        """
        super().__init__(master)
        self.ik = W.BatchIK(platform)
        self.legs_fn = legs_fn
        self.make_serial = make_serial
        self.factor = factor
        self.dt = dt
        self.pose_file = pose_file
        self.limits_fn = limits_fn
        self.on_run_state = on_run_state
        self.before_start = before_start    # -> False cancels the start (encoder check)

        self.settings = load_settings()
        self.series = None
        self._series_key = None
        self.report = None

        # read by the worker (plain attributes, replaced atomically)
        self._gains_target = np.array(self.settings['factors'], float)
        self._master_target = 1.0

        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.hard_stop = threading.Event()
        self._worker = None
        self._running = False
        self._run_series = None
        self._run_start = None

        n = int(PLOT_WINDOW_S / dt) + 1
        self.t = collections.deque(maxlen=n)
        self.mot = [collections.deque(maxlen=n) for _ in range(6)]

        self._build_controls()
        self._build_settings()
        self._build_plot()
        self._load_into_widgets(self.settings)
        self.after(300, self._initial_preview)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_controls(self):
        bar = ttk.Frame(self)
        bar.pack(side=tk.TOP, fill=tk.X)
        self.start_btn = ttk.Button(bar, text='Start', style='Accent.TButton', command=self._on_start)
        self.start_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.stop_btn = ttk.Button(bar, text='Stop', style='Danger.TButton',
                                   command=self._on_stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.preview_btn = ttk.Button(bar, text='Preview', command=self._on_preview)
        self.preview_btn.pack(side=tk.LEFT, padx=4, pady=4)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)
        ttk.Label(bar, text='Amplitude').pack(side=tk.LEFT)
        self.master_var = tk.DoubleVar(value=100.0)
        ttk.Scale(bar, from_=0, to=100, variable=self.master_var, length=160,
                  command=self._on_master).pack(side=tk.LEFT, padx=6)
        self.master_lbl = ttk.Label(bar, text='100 %', width=6)
        self.master_lbl.pack(side=tk.LEFT)
        self.status = tk.StringVar(value='idle -- waves are centred on the current pose')
        ttk.Label(bar, textvariable=self.status, anchor='w').pack(side=tk.LEFT, padx=12)

    def _build_settings(self):
        body = ttk.Frame(self)
        body.pack(side=tk.TOP, fill=tk.X, padx=8)

        sea = ttk.LabelFrame(body, text='Sea state (JONSWAP, Froude-scaled)', padding=6)
        sea.grid(row=0, column=0, sticky='nw', padx=4, pady=4)
        self.sea_vars = {}
        half = (len(SEA_FIELDS) + 1) // 2
        for n, (key, label, _) in enumerate(SEA_FIELDS):
            r, c = n % half, (n // half) * 2
            ttk.Label(sea, text=label).grid(row=r, column=c, sticky='w', padx=(10 if c else 0, 0))
            var = tk.StringVar()
            e = ttk.Entry(sea, textvariable=var, width=8, justify=tk.RIGHT)
            e.grid(row=r, column=c + 1, padx=4, pady=1)
            self.sea_vars[key] = var
        extra = ttk.Frame(sea)
        extra.grid(row=half, column=0, columnspan=4, sticky='w', pady=(4, 0))
        self.rand_var = tk.BooleanVar()
        ttk.Checkbutton(extra, text='Random amplitudes (Rayleigh)',
                        variable=self.rand_var).pack(side=tk.LEFT)
        ttk.Button(extra, text='New seed', command=self._new_seed).pack(side=tk.LEFT, padx=8)
        self.derived_lbl = ttk.Label(sea, text='', foreground=theme.TEXT_MUTED,
                                     font=('TkDefaultFont', 8), justify=tk.LEFT)
        self.derived_lbl.grid(row=half + 1, column=0, columnspan=4, sticky='w', pady=(4, 0))

        resp = ttk.LabelFrame(body, text='Ship response factors (live)', padding=6)
        resp.grid(row=0, column=1, sticky='nw', padx=4, pady=4)
        self.factor_vars = []
        self.factor_lbls = []
        for i, (dof, ax) in enumerate(zip(W.DOFS, W.AXES)):
            lbl = ttk.Label(resp, text=f'{dof} ({ax})', width=12)
            lbl.grid(row=i, column=0, sticky='w')
            self.factor_lbls.append(lbl)
            var = tk.StringVar()
            ttk.Entry(resp, textvariable=var, width=6, justify=tk.RIGHT).grid(row=i, column=1, padx=4, pady=1)
            ttk.Label(resp, text=BASE_TEXT[i], foreground=theme.TEXT_MUTED,
                      font=('TkDefaultFont', 8)).grid(row=i, column=2, sticky='w')
            self.factor_vars.append(var)
        ttk.Separator(resp, orient=tk.HORIZONTAL).grid(row=6, column=0, columnspan=3,
                                                       sticky='ew', pady=(6, 4))
        ttk.Label(resp, text='Rot. centre', width=12).grid(row=7, column=0, sticky='w')
        self.pivot_var = tk.StringVar()
        ttk.Entry(resp, textvariable=self.pivot_var, width=6, justify=tk.RIGHT).grid(
            row=7, column=1, padx=4, pady=1)
        self.pivot_note = ttk.Label(resp, text='mm above top joints (\u2212 below)',
                                    foreground=theme.TEXT_MUTED, font=('TkDefaultFont', 8))
        self.pivot_note.grid(row=7, column=2, sticky='w')
        ttk.Label(resp, text='Bow along', width=12).grid(row=8, column=0, sticky='w')
        self.mount_var = tk.StringVar(value='+X1')
        self.mount_combo = ttk.Combobox(resp, textvariable=self.mount_var, width=5,
                                        values=list(W.MOUNTS), state='readonly')
        self.mount_combo.grid(row=8, column=1, padx=4, pady=1)
        ttk.Label(resp, text='platform axis the bow points along', foreground=theme.TEXT_MUTED,
                  font=('TkDefaultFont', 8)).grid(row=8, column=2, sticky='w')
        btns = ttk.Frame(resp)
        btns.grid(row=9, column=0, columnspan=3, sticky='w', pady=(6, 0))
        ttk.Button(btns, text='Apply + check', style='Accent.TButton',
                   command=self._on_apply).pack(side=tk.LEFT)
        ttk.Button(btns, text='Revert', command=lambda: self._load_into_widgets(self.settings)).pack(
            side=tk.LEFT, padx=4)

        chk = ttk.LabelFrame(body, text='Check against leg limits', padding=6)
        chk.grid(row=0, column=2, sticky='nw', padx=4, pady=4)
        self.verdict_lbl = tk.Label(chk, text=' not checked ', fg='white', bg='#6b7280',
                                    font=('TkDefaultFont', 9, 'bold'))
        self.verdict_lbl.pack(anchor='w')
        self.report_lbl = ttk.Label(chk, text='', justify=tk.LEFT, font=('TkFixedFont', 8))
        self.report_lbl.pack(anchor='w', pady=(4, 0))

        pol = ttk.LabelFrame(body, text='Wave heading vs ship', padding=4)
        pol.grid(row=0, column=3, sticky='nw', padx=4, pady=4)
        self.polar = tk.Canvas(pol, width=POLAR_SIZE, height=POLAR_SIZE + 26,
                               bg='white', highlightthickness=0)
        self.polar.pack()
        # redraw as you type / pick, before Apply
        self.sea_vars['heading_deg'].trace_add('write', lambda *a: self._draw_polar())
        self.mount_var.trace_add('write', lambda *a: self._on_mount_widget())

    def _build_plot(self):
        self.fig = Figure(figsize=(11, 3.2), dpi=100)
        self.fig.patch.set_facecolor(theme.BG)
        self.ax_t = self.fig.add_subplot(1, 2, 1)
        self.ax_r = self.fig.add_subplot(1, 2, 2)
        self.ax_t.set_title('Translation of joint-plane centre (mm, from start)')
        self.ax_r.set_title('Rotation (deg, from start pose)')
        for ax in (self.ax_t, self.ax_r):
            ax.set_xlabel('t [s]')
            ax.set_facecolor('white')
            ax.grid(True, color=theme.PLOT_GRID, linewidth=0.6)
            for sp in ax.spines.values():
                sp.set_color(theme.PLOT_SPINE)
            ax.tick_params(colors=theme.TEXT_MUTED, labelsize=8)
        self.lines = []
        for i in range(6):
            ax = self.ax_t if i < 3 else self.ax_r
            self.lines.append(ax.plot([], [], color=DOF_COLORS[i], linewidth=1.1,
                                      label=f'{W.DOFS[i]} ({W.AXES[i]})')[0])
        self.ax_t.legend(loc='upper right', fontsize=8, frameon=False)
        self.ax_r.legend(loc='upper right', fontsize=8, frameon=False)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        tb = ttk.Frame(self)
        tb.pack(side=tk.TOP, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _load_into_widgets(self, s):
        for key, var in self.sea_vars.items():
            var.set(f'{s[key]:g}' if not isinstance(s[key], int) else str(s[key]))
        self.rand_var.set(bool(s['random_amp']))
        for var, f in zip(self.factor_vars, s['factors']):
            var.set(f'{f:g}')
        self.pivot_var.set(f"{s['pivot_mm']:g}")
        inv = {v: k for k, v in W.MOUNTS.items()}
        self.mount_var.set(inv.get(int(s.get('mount_deg', 0)) % 360, '+X1'))

    def _parse(self):
        s = copy.deepcopy(self.settings)
        for key, label, kind in SEA_FIELDS:
            try:
                s[key] = kind(float(self.sea_vars[key].get())) if kind is int else kind(self.sea_vars[key].get())
            except ValueError:
                raise ValueError(f'{label.split("(")[0].strip()}: not a number')
        s['random_amp'] = bool(self.rand_var.get())
        try:
            s['factors'] = [float(v.get()) for v in self.factor_vars]
        except ValueError:
            raise ValueError('response factors must be numbers')
        try:
            s['pivot_mm'] = float(self.pivot_var.get())
        except ValueError:
            raise ValueError('rotation centre: not a number')
        s['mount_deg'] = W.MOUNTS.get(self.mount_var.get(), 0)
        if s['Hs'] <= 0 or s['Tp'] <= 0:
            raise ValueError('Hs and Tp must be positive')
        if not 1 <= s['gamma'] <= 7:
            raise ValueError('gamma must be in [1, 7]')
        if s['scale'] < 1:
            raise ValueError('scale must be >= 1 (model = full / scale)')
        if not 0 < s['w_lo'] < s['w_hi']:
            raise ValueError('band: need 0 < low < high')
        if s['repeat_s'] < 10:
            raise ValueError('repeat period must be at least 10 s')
        if s['ramp_s'] < 0.5:
            raise ValueError('fade in/out must be at least 0.5 s')
        if s['duration_s'] < 0 or s['leg_a_max'] <= 0:
            raise ValueError('duration >= 0 and leg accel limit > 0')
        return s

    @staticmethod
    def _sea_key(s, dt):
        return tuple(s[k] for k in W.SEA_KEYS) + (dt,)

    def _read_pose(self):
        path = self.pose_file() if callable(self.pose_file) else self.pose_file
        with open(path) as f:
            pose = np.array(json.load(f), float)
        if pose.shape != (6,):
            raise ValueError('expected 6 values')
        return pose, path

    def _limits(self):
        lim = self.limits_fn()
        lim = dict(lim)
        lim['leg_v_max'] = min(lim['leg_v_max'], STEP_CAP / self.factor)
        return lim

    def _new_seed(self):
        self.sea_vars['seed'].set(str(random.randrange(1, 2 ** 31)))

    def _on_master(self, _=None):
        v = float(self.master_var.get())
        self.master_lbl.config(text=f'{v:.0f} %')
        self._master_target = v / 100.0

    def _on_apply(self, quiet=False):
        """Parse, (re)build the series if the sea state changed, check, show.
        While running only the response factors may change."""
        try:
            s = self._parse()
        except ValueError as e:
            if not quiet:
                messagebox.showerror('Waves', str(e))
            return False
        if self._running:
            changed = [k for k in W.SEA_KEYS + ('ramp_s', 'duration_s', 'leg_a_max', 'pivot_mm', 'mount_deg')
                       if s[k] != self.settings[k]]
            if changed:
                messagebox.showinfo('Waves', 'Only the response factors (and amplitude) can '
                                    'change while running. Stop to change the sea state '
                                    'the rotation centre or the bow direction.')
                return False
            rep = self._check(self._run_series, s, self._run_start)
            if rep is None:
                return False
            if not rep['ok']:
                messagebox.showerror('Waves', 'Not applied -- these factors exceed the leg limits:\n\n'
                                     + self._report_text(rep, s))
                return False
            self.settings['factors'] = s['factors']
            self._gains_target = np.array(s['factors'], float)
            self._save()
            self._show_report(rep, s)
            self.status.set('factors applied (gliding in)')
            return True
        try:
            series = self._get_series(s)
        except ValueError as e:
            if not quiet:
                messagebox.showerror('Waves', str(e))
            return False
        try:
            start, _ = self._read_pose()
        except (OSError, ValueError) as e:
            self.report = None
            self.verdict_lbl.config(text=' not checked ', bg='#6b7280')
            self.report_lbl.config(text=f"can't read pose file: {e}")
            return False
        self.settings = s
        self._gains_target = np.array(s['factors'], float)
        self._save()
        self._show_derived(series, s)
        rep = self._check(series, s, start)
        if rep is not None:
            self._show_report(rep, s)
        return rep is not None and rep['ok']

    def _get_series(self, s):
        key = self._sea_key(s, self.dt)
        if key != self._series_key:
            self.series = W.WaveSeries(s, self.dt)
            self._series_key = key
        return self.series

    def _check(self, series, s, start):
        try:
            self.config(cursor='watch')
            self.update_idletasks()
            rep = W.check(series, self.ik, np.array(s['factors'], float), start,
                          self._limits(), s['leg_a_max'], s['ramp_s'], s['pivot_mm'],
                          s.get('mount_deg', 0))
        except Exception as e:
            messagebox.showerror('Waves', f'check failed: {e!r}')
            return None
        finally:
            self.config(cursor='')
        self.report = rep
        return rep

    def _save(self):
        try:
            with open(SETTINGS_FILE, 'w') as f:
                json.dump(self.settings, f, indent=2)
        except OSError:
            pass

    def _show_derived(self, ws, s):
        full_rep = ws.T_rep * math.sqrt(s['scale'])
        self.derived_lbl.config(text=(
            f'model: Hs {ws.Hs_m * 1000:.1f} mm (in band {ws.Hs_band_mm:.1f}), Tp {ws.Tp_m:.2f} s, '
            f'{ws.n_components} components\n'
            f'repeats every {ws.T_rep:.0f} s model = {full_rep / 60:.1f} min full scale\n'
            f'rotation centre {s["pivot_mm"]:+.0f} mm = {s["pivot_mm"] * s["scale"] / 1000:+.2f} m '
            f'full scale, from the top joints'))

    @staticmethod
    def _report_text(r, s):
        mp = r['motion_peak']
        fm = r['fit_multiplier']
        fit = 'any size' if fm == float('inf') else f'{fm * 100:.0f} %'

        def flag(bad):
            return '  OVER' if bad else ''
        return (
            f'legs  {r["ext_lo"]:+.1f} / {r["ext_hi"]:+.1f} mm{flag(r["over_ext"])}\n'
            f'      room {r["leg_room_lo"]:+.0f} / {r["leg_room_hi"]:+.0f} mm\n'
            f'speed {r["v_peak"]:.0f} / {r["v_max"]:.0f} mm/s{flag(r["v_peak"] > r["v_max"])}\n'
            f'accel {r["a_peak"]:.0f} / {r["a_max"]:.0f} mm/s²{flag(r["a_peak"] > r["a_max"])}\n'
            f'surge {mp[0]:.1f}  sway {mp[1]:.1f} mm\n'
            f'heave {mp[2]:.1f} mm\n'
            f'roll {math.degrees(mp[3]):.2f}  pitch {math.degrees(mp[4]):.2f}\n'
            f'yaw {math.degrees(mp[5]):.2f} deg\n'
            f'fits up to {fit}')

    # ------------------------------------------------------------------
    # Bow direction + polar heading plot
    # ------------------------------------------------------------------
    def _widget_mount(self):
        return W.MOUNTS.get(self.mount_var.get(), 0)

    def _on_mount_widget(self):
        labels = W.axis_labels(self._widget_mount())
        for lbl, dof, ax in zip(self.factor_lbls, W.DOFS, labels):
            lbl.config(text=f'{dof} ({ax})')
        for line, dof, ax in zip(self.lines, W.DOFS, labels):
            line.set_label(f'{dof} ({ax})')
        self.ax_t.legend(loc='upper right', fontsize=8, frameon=False)
        self.ax_r.legend(loc='upper right', fontsize=8, frameon=False)
        self.canvas.draw_idle()
        self._draw_polar()

    def _draw_polar(self):
        """Ship-relative compass: bow up, port to the left. The blue arrow comes
        in from where the waves come from and points the way they travel
        (heading 0 = following, 180 = head seas); the grey inset shows where the
        platform's +X1 / +X2 point for the chosen mounting."""
        c = self.polar
        c.delete('all')
        try:
            beta = float(self.sea_vars['heading_deg'].get())
        except ValueError:
            beta = None
        mount = self._widget_mount()
        S = POLAR_SIZE
        cx = cy = S / 2
        R = S / 2 - 22

        def pt(ang_deg, r):        # ship frame -> screen (bow up, +angle toward port/left)
            a = math.radians(ang_deg)
            return cx - r * math.sin(a), cy - r * math.cos(a)

        for k in (1, 2, 3):
            r = R * k / 3
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline=theme.PLOT_GRID)
        for a in range(0, 360, 30):
            c.create_line(cx, cy, *pt(a, R), fill=theme.PLOT_GRID)
        for a in (0, 90, 180, 270):
            x, y = pt(a, R + 11)
            c.create_text(x, y, text=f'{a}°', fill=theme.TEXT_MUTED, font=('TkDefaultFont', 7))

        # Inset, top-left corner: where the platform's +X1 / +X2 point,
        # drawn in the same bow-up orientation as the compass.
        ox, oy, l = 28, 27, 12
        for name, ang in (('X1', -mount), ('X2', 90 - mount)):
            r_ = math.radians(ang)
            ex, ey = ox - l * math.sin(r_), oy - l * math.cos(r_)
            c.create_line(ox, oy, ex, ey, fill='#6b7280', arrow=tk.LAST, arrowshape=(5, 6, 2))
            c.create_text(ox - (l + 8) * math.sin(r_), oy - (l + 7) * math.cos(r_), text=name,
                          fill='#6b7280', font=('TkDefaultFont', 7))

        # ship, bow up
        L, B = R * 0.78, R * 0.2
        hull = [pt(0, L / 2),
                (cx - B / 2, cy - L / 4), (cx - B / 2, cy + L / 2),
                (cx + B / 2, cy + L / 2), (cx + B / 2, cy - L / 4)]
        c.create_polygon(*[v for p in hull for v in p], fill='#cbd5e1', outline=theme.BORDER)
        c.create_text(*pt(0, L / 2 + 7), text='bow', fill=theme.TEXT_MUTED, font=('TkDefaultFont', 6))

        if beta is not None:
            # waves come FROM beta + 180 and travel toward beta: arrow from the
            # rim inward, crest marks behind it, stopping short of the ship
            src = beta + 180
            c.create_line(*pt(src, R * 1.0), *pt(src, R * 0.5), fill=theme.ACCENT, width=3,
                          arrow=tk.LAST, arrowshape=(10, 12, 5))
            a_ = math.radians(beta)
            px, py = 8 * math.cos(a_), -8 * math.sin(a_)    # screen direction along a crest
            for frac in (0.93, 0.78):
                mx, my = pt(src, R * frac)
                c.create_line(mx - px, my - py, mx + px, my + py, fill=theme.ACCENT, width=2)
            c.create_text(cx, S + 14, text=f'{beta % 360:.0f}°  {W.sea_type(beta)}',
                          fill=theme.BORDER, font=('TkDefaultFont', 9, 'bold'))
        else:
            c.create_text(cx, S + 14, text='heading: not a number', fill=theme.DANGER,
                          font=('TkDefaultFont', 8))

    def _show_report(self, r, s):
        ok = r['ok']
        self.verdict_lbl.config(text=' FITS ' if ok else ' EXCEEDS LIMITS ',
                                bg='#15803d' if ok else theme.DANGER)
        self.report_lbl.config(text=self._report_text(r, s))

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------
    def _initial_preview(self):
        try:
            self._on_apply(quiet=True)
            if self.series is not None:
                self._draw_preview()
        except Exception:
            pass

    def _on_preview(self):
        """Plot the first PREVIEW_S seconds (fade-in included) of the current
        settings. Shown even if they exceed the limits, so you can see why."""
        if self._running:
            return
        self._on_apply()
        if self.series is not None:
            self._draw_preview()

    def _draw_preview(self):
        ws, s = self.series, self.settings
        n = int(PREVIEW_S / self.dt)
        t = np.arange(n) * self.dt
        u = np.clip(t / s['ramp_s'], 0, 1)
        env = (1 - np.cos(np.pi * u)) / 2 * (self._master_target)
        g = np.array(s['factors'], float)
        try:
            start, _ = self._read_pose()
        except (OSError, ValueError):
            start = np.zeros(6)
        M = W.mount_matrix(s.get('mount_deg', 0))
        poses = W.apply_pivot(start + (M @ (env * g[:, None] * ws.base[:, :n])).T,
                              start, s['pivot_mm'])
        mot = M.T @ (poses - start).T          # plot in the ship frame
        for i in range(6):
            y = mot[i] if i < 3 else np.degrees(mot[i])
            self.lines[i].set_data(t, y)
        for ax in (self.ax_t, self.ax_r):
            ax.set_xlim(0, PREVIEW_S)
            ax.relim()
            ax.autoscale_view(scalex=False)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Run control (GUI thread)
    # ------------------------------------------------------------------
    @property
    def running(self):
        return self._running

    def set_start_enabled(self, enabled):
        if not self._running:
            st = tk.NORMAL if enabled else tk.DISABLED
            self.start_btn.config(state=st)
            self.preview_btn.config(state=st)

    def _on_start(self):
        if self._worker is not None and self._worker.is_alive():
            return
        if self.before_start and not self.before_start():
            return
        if not self._on_apply():
            if self.report is not None and not self.report['ok']:
                messagebox.showerror('Waves', 'This sea state exceeds the leg limits:\n\n'
                                     + self._report_text(self.report, self.settings)
                                     + '\n\nLower the factors (or Hs), or raise the leg '
                                       'limits on the SpaceMouse tab.')
            return
        try:
            start, path = self._read_pose()
        except (OSError, ValueError) as e:
            messagebox.showerror('Waves', f"Can't read pose file: {e}")
            return
        self._run_series = self.series
        self._run_start = start
        self.stop_event.clear()
        self.hard_stop.clear()
        self.t.clear()
        for d in self.mot:
            d.clear()
        self._running = True
        self.start_btn.config(state=tk.DISABLED)
        self.preview_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL, text='Stop')
        self.status.set('starting...')
        if self.on_run_state:
            self.on_run_state('running')
        snap = dict(series=self.series, settings=copy.deepcopy(self.settings),
                    start=start.copy(), pose_file=path)
        self._worker = threading.Thread(target=self._control_loop, args=(snap,), daemon=True)
        self._worker.start()
        self.after(50, self._drain)

    def _on_stop(self):
        if not self.stop_event.is_set():
            self.stop_event.set()
            self.stop_btn.config(text='Stop now')
            self.status.set('fading out, then back to the start pose... (Stop now = halt immediately)')
        else:
            self.hard_stop.set()
            self.stop_btn.config(state=tk.DISABLED)
            self.status.set('halting...')

    def _drain(self):
        last = None
        finished = False
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'data':
                    last = payload
                    self.t.append(payload['t'])
                    for i in range(6):
                        v = payload['ship'][i]
                        self.mot[i].append(v if i < 3 else math.degrees(v))
                elif kind == 'status':
                    self.status.set(payload)
                elif kind == 'done':
                    finished = True
        except queue.Empty:
            pass
        if last is not None:
            t = list(self.t)
            for i in range(6):
                self.lines[i].set_data(t, list(self.mot[i]))
            hi = max(PLOT_WINDOW_S, t[-1])
            for ax in (self.ax_t, self.ax_r):
                ax.set_xlim(hi - PLOT_WINDOW_S, hi)
                ax.relim()
                ax.autoscale_view(scalex=False)
            self.canvas.draw_idle()
        if finished:
            self._running = False
            self.start_btn.config(state=tk.NORMAL)
            self.preview_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED, text='Stop')
            if self.on_run_state:
                self.on_run_state('idle')
        else:
            self.after(50, self._drain)

    # ------------------------------------------------------------------
    # Control loop (worker thread) -- only talks to the GUI through self.q
    # ------------------------------------------------------------------
    def _status(self, msg):
        self.q.put(('status', msg))

    def _control_loop(self, snap):
        ws, s, start, pose_file = snap['series'], snap['settings'], snap['start'], snap['pose_file']
        dt = self.dt
        ramp = s['ramp_s']
        pivot = float(s.get('pivot_mm', 0.0))
        M = W.mount_matrix(s.get('mount_deg', 0))
        try:
            ser = self.make_serial()
            ser.ON()
        except Exception as e:
            self._status(f'serial: {e} -- tick "Dry run" to test without hardware')
            self.q.put(('done', None))
            return
        dry = getattr(ser, 'dry', False)

        L_est = np.array(self.legs_fn(start), float)
        rate = np.zeros(6)
        t_sent = [None]

        def advance(to):
            nonlocal L_est
            if t_sent[0] is not None:
                L_est = L_est + rate / self.factor * (to - t_sent[0])
            t_sent[0] = to

        def send(speeds):
            advance(time.perf_counter())
            ser.pack_on([1 if x else 0 for x in speeds])
            ser.pack_dir([1 if x > 0 else 0 for x in speeds])
            ser.pack_speed([abs(int(x)) for x in speeds])
            ser.MOTOR()
            rate[:] = speeds

        u = 0.0                                    # fade progress 0..1
        gains = self._gains_target.copy()
        master = 0.0 + self._master_target
        t0 = time.perf_counter()
        prev = t0
        next_tick = t0
        finished = False
        note = ''
        last_pose = start.copy()
        last_status = 0.0
        self._status('running' + (' (dry run)' if dry else '') + ' -- fading in')
        try:
            while True:
                if self.hard_stop.is_set():
                    break
                now = time.perf_counter()
                advance(now)
                h = now - prev
                prev = now
                t = now - t0
                if s['duration_s'] > 0 and t >= s['duration_s'] and not self.stop_event.is_set():
                    self.stop_event.set()
                    self._status('duration reached -- fading out')
                stopping = self.stop_event.is_set()

                # Fade (cosine) and glide factor / amplitude changes. A
                # first-order glide with time constant `ramp` changes at most
                # 1/ramp of full amplitude per second -- inside the pi/(2 ramp)
                # allowance the pre-run check reserved for the fades.
                u = min(1.0, u + h / ramp) if not stopping else max(0.0, u - h / ramp)
                env = (1 - math.cos(math.pi * u)) / 2
                k = min(1.0, h / ramp)
                gains += (self._gains_target - gains) * k
                master += (self._master_target - master) * k

                amp = env * master * gains
                target = W.apply_pivot(start + M @ (amp * ws.at(t + dt)), start, pivot)[0]
                L_target = np.array(self.legs_fn(target), float)
                vel = (L_target - L_est) / dt
                sps = np.clip(np.round(vel * self.factor), -STEP_CAP, STEP_CAP).astype(int)
                eff = np.where(np.abs(sps) >= MIN_SPS, sps, 0)

                if stopping and u <= 0.0 and not np.any(eff):
                    finished = True
                    break
                send(eff)
                check = getattr(ser, 'enc_check', None)
                if check:
                    L_est = L_est + check(L_est)   # fault check; closed loop: correction
                last_pose = W.apply_pivot(start + M @ (amp * ws.at(t)), start, pivot)[0]
                self.q.put(('data', {'t': t, 'mot': list(last_pose - start),
                                     'ship': list(M.T @ (last_pose - start))}))

                if now - last_status > 1.0 and not stopping:
                    last_status = now
                    self._status(f'running{" (dry run)" if dry else ""} -- t = {t:5.0f} s model '
                                 f'({t * math.sqrt(s["scale"]) / 60:.1f} min full scale), '
                                 f'fade {env * 100:3.0f} %')
                next_tick += dt
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -dt:
                    next_tick = time.perf_counter()
        except EncoderFault as e:
            note = f'ENCODER FAULT: {e} -- motors stopped'
        except Exception as e:
            note = f'serial error mid-run ({e}) -- motors may still be running!'
        finally:
            try:
                send([0] * 6)
            except Exception:
                pass
            for step in (ser.OFF, ser.ser.close):
                try:
                    step()
                except Exception:
                    pass
            final = start if finished else last_pose
            try:
                with open(pose_file, 'w') as f:
                    json.dump([float(x) for x in final], f)
                saved = f'pose saved to {pose_file}'
            except OSError as e:
                saved = f'could not save pose: {e}'
            parts = [note or ('back at start pose' if finished else 'halted'), saved]
            if dry:
                parts.append(ser.summary())
            self._status(' -- '.join(parts))
            self.q.put(('done', None))
