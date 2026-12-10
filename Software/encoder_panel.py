"""
encoder_panel.py -- the Encoders tab.

Shows what the leg encoders measure, live:
  - a table per leg: shaft angle, turns, extension from home, error against
    where the control loop thinks the leg is, total closed-loop correction
    this run, and magnet status
  - two rolling plots: extension from home (measured solid, expected dashed)
    and the error (measured - expected) with the fault limit

During a run (any tab) the data comes from the run itself. When nothing is
running, Monitor opens the link and just reads the encoders (motors stay
off) -- handy for moving the platform by hand and checking each leg reads
sensibly.

Buttons
  Monitor         read the encoders while idle
  Set home here   the platform is at home right now: make the encoders agree
                  (keeps direction and mm per turn, resets the home angle and
                  the saved pose to 0). The quick reset after homing by hand.
  Calibrate...    full calibration: moves each leg out 3 mm and back
  Clear plot

All hardware actions are callbacks into app.py; this file only draws.
"""

import collections
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import theme
from enc_link import COUNTS, FAULT_TOL_MM, EncoderFault, magnet_text

WINDOW_S = 20.0
LEG_COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4']
MONITOR_HZ = 25


class EncoderPanel(ttk.Frame):
    def __init__(self, master, model_fn, open_link, prepare, on_set_home, on_calibrate,
                 set_busy):
        """
        model_fn()      -> the EncoderModel in use (real or dry)
        open_link()     -> an encoder-capable serial link (EncCommand or dry)
        prepare()       -> before Monitor: snap / check the reference; False = cancel
        on_set_home()   -> 'Set home here' (app asks to confirm)
        on_calibrate()  -> 'Calibrate...'
        set_busy(bool)  -> lock the other tabs while monitoring
        """
        super().__init__(master)
        self.model_fn = model_fn
        self.open_link = open_link
        self.prepare = prepare
        self.on_set_home = on_set_home
        self.on_calibrate = on_calibrate
        self.set_busy = set_busy
        self._mon_thread = None
        self._mon_stop = threading.Event()
        self._mon_error = None
        self._t0 = time.perf_counter()
        self._buf = collections.deque(maxlen=int(WINDOW_S * 100))
        self._last = None
        self._diag = None             # latest diagnostics from the Pico (Monitor)
        self._idle = True
        self._build()
        self.after(100, self._refresh)

    # ------------------------------------------------------------------
    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)
        self.mon_btn = ttk.Button(bar, text='Monitor', command=self._toggle_monitor)
        self.mon_btn.pack(side=tk.LEFT)
        self.home_btn = ttk.Button(bar, text='Set home here…', command=self.on_set_home)
        self.home_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.cal_btn = ttk.Button(bar, text='Calibrate…', command=self.on_calibrate)
        self.cal_btn.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(bar, text='Clear plot', command=self._clear).pack(side=tk.LEFT, padx=(8, 0))
        self.status = tk.StringVar(value='idle -- Monitor reads the encoders with the motors off')
        ttk.Label(bar, textvariable=self.status, anchor='w').pack(side=tk.LEFT, padx=12)

        # per-leg table
        tbl = ttk.Frame(self)
        tbl.pack(side=tk.TOP, fill=tk.X, padx=8)
        heads = ['', 'angle °', 'turns', 'ext mm', 'error mm', 'corrected mm', 'magnet', 'gain']
        for c, h in enumerate(heads):
            ttk.Label(tbl, text=h, foreground=theme.TEXT_MUTED, width=12 if c else 6,
                      anchor='e' if c else 'w').grid(row=0, column=c, sticky='e')
        self.cells = []
        for i in range(6):
            tk.Label(tbl, text=f'Leg{i + 1}', fg=LEG_COLORS[i],
                     font=('TkDefaultFont', 9, 'bold')).grid(row=i + 1, column=0, sticky='w')
            row = []
            for c in range(1, len(heads)):
                lbl = ttk.Label(tbl, text='--', width=20 if c == 6 else 12, anchor='e',
                                font=('TkFixedFont', 9))
                lbl.grid(row=i + 1, column=c, sticky='e')
                row.append(lbl)
            self.cells.append(row)

        # plots
        fig = Figure(figsize=(8, 5), dpi=100)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.09, hspace=0.25)
        self.ax_ext = fig.add_subplot(211)
        self.ax_err = fig.add_subplot(212, sharex=self.ax_ext)
        self.ax_ext.set_ylabel('extension from home (mm)')
        self.ax_err.set_ylabel('measured - expected (mm)')
        self.ax_err.set_xlabel('time (s)')
        for ax in (self.ax_ext, self.ax_err):
            ax.grid(True, alpha=0.3)
        self.l_meas = [self.ax_ext.plot([], [], color=LEG_COLORS[i], lw=1.3,
                                        label=f'Leg{i + 1}')[0] for i in range(6)]
        self.l_exp = [self.ax_ext.plot([], [], color=LEG_COLORS[i], lw=0.9, ls='--')[0]
                      for i in range(6)]
        self.l_err = [self.ax_err.plot([], [], color=LEG_COLORS[i], lw=1.1)[0]
                      for i in range(6)]
        for y in (FAULT_TOL_MM, -FAULT_TOL_MM):
            self.ax_err.axhline(y, color='#999999', lw=0.8, ls=':')
        self.ax_ext.legend(loc='upper left', ncol=6, fontsize=8, frameon=False)
        self.ax_ext.text(0.99, 0.02, 'solid = encoders, dashed = expected', fontsize=7,
                         ha='right', transform=self.ax_ext.transAxes, color='#777777')
        self._hint = self.ax_ext.text(0.5, 0.5, '', ha='center', va='center', fontsize=10,
                                      color='#b45309', transform=self.ax_ext.transAxes)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)

    # ------------------------------------------------------------------
    def set_idle(self, idle):
        """Called by the app when any tab starts/stops driving the platform."""
        self._idle = idle
        mon = self._mon_thread is not None
        state = tk.NORMAL if idle and not mon else tk.DISABLED
        self.home_btn.config(state=state)
        self.cal_btn.config(state=state)
        self.mon_btn.config(state=tk.NORMAL if (idle or mon) else tk.DISABLED)

    def _clear(self):
        self._buf.clear()
        self._t0 = time.perf_counter()
        self._redraw()

    # -- Monitor ---------------------------------------------------------
    def _toggle_monitor(self):
        if self._mon_thread is not None:
            self._mon_stop.set()
            self.status.set('stopping monitor...')
            return
        if not self.prepare():
            return
        self._mon_stop.clear()
        self._mon_error = None
        self._mon_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._mon_thread.start()
        self.mon_btn.config(text='Stop monitor')
        self.set_busy(True)
        self.set_idle(False)
        self.status.set('monitoring -- motors off, move the platform by hand if you like')
        self.after(100, self._watch_monitor)

    def _watch_monitor(self):
        if self._mon_thread is not None and self._mon_thread.is_alive():
            self.after(100, self._watch_monitor)
            return
        self._mon_thread = None
        self.mon_btn.config(text='Monitor')
        self.set_busy(False)
        self.status.set(f'monitor stopped: {self._mon_error}' if self._mon_error
                        else 'monitor stopped')

    def _monitor_loop(self):
        ser = None
        try:
            ser = self.open_link()
            m = self.model_fn()
            next_diag = 0.0
            while not self._mon_stop.is_set():
                if time.perf_counter() >= next_diag:
                    next_diag = time.perf_counter() + 0.5
                    d = ser.read_diag()
                    if d is not None:
                        self._diag = d
                counts, session, status, t_rx = ser.wait_frame()
                meas = None
                if m.calibrated and m.referenced(session):
                    meas = m.legs(counts)
                m.trace.append({'t': t_rx, 'counts': list(counts), 'status': status,
                                'meas': meas, 'exp': None, 'corr': None})
                time.sleep(1.0 / MONITOR_HZ)
        except EncoderFault as e:
            self._mon_error = str(e)
        except Exception as e:
            self._mon_error = f'{e}'
        finally:
            if ser is not None:
                for step in (ser.close_reader, ser.ser.close):
                    try:
                        step()
                    except Exception:
                        pass

    # -- drawing -----------------------------------------------------------
    def _refresh(self):
        m = self.model_fn()
        tr = m.trace
        got = False
        while tr:
            try:
                d = tr.popleft()
            except IndexError:
                break
            self._buf.append(d)
            self._last = d
            got = True
        if got:
            self._update_table(m)
            if self.winfo_ismapped():
                self._redraw()
        self.after(100, self._refresh)

    def _update_table(self, m):
        d = self._last
        home = m.home_legs
        cal = m.cal
        for i in range(6):
            c = d['counts'][i]
            row = self.cells[i]
            row[0].config(text=f'{(c % COUNTS) * 360.0 / COUNTS:7.1f}')
            if cal is not None:
                rel = c - (m.ref['offset'][i] if m.ref else cal['home_raw'][i])
                row[1].config(text=f'{cal["sign"][i] * rel / COUNTS:+8.3f}')
            else:
                row[1].config(text=f'{c / COUNTS:+8.3f}')
            row[2].config(text='--' if d['meas'] is None else f'{d["meas"][i] - home[i]:+8.3f}')
            row[3].config(text='--' if d['exp'] is None
                          else f'{d["meas"][i] - d["exp"][i]:+8.3f}')
            row[4].config(text=f'{m.corr_total[i]:+8.3f}')
            flagged = d['status'] >> i & 1
            if self._diag is not None:
                txt = magnet_text(self._diag, i)
                row[6].config(text=str(self._diag['agc'][i]))
            else:
                txt = 'FLAGGED' if flagged else 'ok'
                row[6].config(text='--')
            warn = txt != 'ok'
            row[5].config(text=txt, foreground='#c0392b' if flagged else '#b45309' if warn else '')

    def _redraw(self):
        buf = list(self._buf)
        if not buf:
            for ln in self.l_meas + self.l_exp + self.l_err:
                ln.set_data([], [])
            self.canvas.draw_idle()
            return
        m = self.model_fn()
        home = m.home_legs
        self._hint.set_text('' if buf[-1]['meas'] is not None else
                            ('not calibrated: raw turns -- Calibrate for mm'
                             if not m.calibrated else
                             'turn count unknown: raw turns -- Set home here, or start a run'))
        t = np.array([d['t'] - self._t0 for d in buf])
        has_m = np.array([d['meas'] is not None for d in buf])
        has_e = np.array([d['exp'] is not None for d in buf])
        raw = not has_m.any()
        self.ax_ext.set_ylabel('turns since start (not calibrated)' if raw
                               else 'extension from home (mm)')
        if raw:
            c0 = np.array(buf[0]['counts'], float)
        for i in range(6):
            if raw:
                self.l_meas[i].set_data(t, [(d['counts'][i] - c0[i]) / COUNTS for d in buf])
            elif has_m.any():
                tm = t[has_m]
                self.l_meas[i].set_data(tm, [d['meas'][i] - home[i] for d in buf if d['meas'] is not None])
            else:
                self.l_meas[i].set_data([], [])
            if has_e.any():
                te = t[has_e]
                sel = [d for d in buf if d['exp'] is not None]
                self.l_exp[i].set_data(te, [d['exp'][i] - home[i] for d in sel])
                self.l_err[i].set_data(te, [d['meas'][i] - d['exp'][i] for d in sel])
            else:
                self.l_exp[i].set_data([], [])
                self.l_err[i].set_data([], [])
        hi = max(WINDOW_S, t[-1])
        self.ax_ext.set_xlim(hi - WINDOW_S, hi)
        for ax in (self.ax_ext, self.ax_err):
            ax.relim()
            ax.autoscale_view(scalex=False)
        lo, hi_y = self.ax_err.get_ylim()
        lim = max(abs(lo), abs(hi_y), 0.1)
        self.ax_err.set_ylim(-lim, lim)
        self.canvas.draw_idle()
