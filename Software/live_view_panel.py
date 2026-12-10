"""
live_view_panel.py
The "Live View" tab: Start/Stop buttons + a live-updating matplotlib canvas,
packaged as a ttk.Frame so it can sit inside a ttk.Notebook alongside the
Timeline and per-trajectory tabs.

Same push()/stop_requested()/done() pattern as the earlier standalone
live_plotter.py -- the control loop runs on a background thread and only
ever talks to this panel through those three calls, so GUI drawing never
blocks the dt-paced motor loop.
"""

import threading
import queue
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import theme


class LiveViewPanel(ttk.Frame):
    def __init__(self, master, n_channels=6, labels=None, colors=None,
                 titles=('Leg Position', 'Leg Velocity'), refresh_ms=50,
                 target=None, args=(), kwargs=None, on_run_state=None,
                 on_reset_pose=None, on_return_zero=None, before_start=None):
        """
        target        : function run on the background thread when Start is
                         pressed, called as target(panel, *args, **kwargs).
        on_run_state  : optional callback(state) fired with 'running' when
                         Start is pressed and 'idle' once the run ends --
                         used by the app to lock/unlock trajectory sliders.
        on_reset_pose : optional callback(), fired when "Reset Pose to 0" is
                         clicked -- the app owns actually writing the file.
        on_return_zero: optional callback(), fired by "Return to 0" -- the app
                         confirms and then calls run_once() with its homing loop.
        """
        super().__init__(master)
        self.n_channels = n_channels
        self.labels = labels or [f'ch{i}' for i in range(n_channels)]
        self.colors = colors or [None] * n_channels
        self.refresh_ms = refresh_ms

        self.target = target
        self.target_args = args
        self.target_kwargs = kwargs or {}
        self.on_run_state = on_run_state
        self.on_reset_pose = on_reset_pose
        self.on_return_zero = on_return_zero
        self.before_start = before_start    # -> False cancels the start (encoder check)

        self.q = queue.Queue()
        self._finished = threading.Event()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._worker = None
        self._error = None      # last error reported by the run, shown at the end

        self.t = []
        self.pos = [[] for _ in range(n_channels)]
        self.vel = [[] for _ in range(n_channels)]

        btn_frame = ttk.Frame(self)
        btn_frame.pack(side=tk.TOP, fill=tk.X)
        self.start_btn = ttk.Button(btn_frame, text='Start', style='Accent.TButton',
                                     command=self._on_start)
        self.start_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.stop_btn = ttk.Button(btn_frame, text='Stop', style='Danger.TButton',
                                    command=self._on_stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.pause_btn = ttk.Button(btn_frame, text='Pause', command=self._on_pause_toggle,
                                     state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, padx=4, pady=4)

        ttk.Separator(btn_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)

        self.loop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_frame, text='Loop', variable=self.loop_var).pack(
            side=tk.LEFT, padx=(0, 2))
        ttk.Label(btn_frame, text='count (blank=\u221e):').pack(side=tk.LEFT)
        self.loop_count_var = tk.StringVar(value='')
        ttk.Entry(btn_frame, textvariable=self.loop_count_var, width=5).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(btn_frame, text='overlap (s):').pack(side=tk.LEFT)
        self.loop_overlap_var = tk.StringVar(value='0')
        ttk.Entry(btn_frame, textvariable=self.loop_overlap_var, width=5).pack(
            side=tk.LEFT, padx=(2, 8))

        ttk.Separator(btn_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)

        self.home_btn = ttk.Button(btn_frame, text='Return to 0',
                                    command=lambda: self.on_return_zero and self.on_return_zero())
        self.home_btn.pack(side=tk.LEFT, padx=4, pady=4)
        self.reset_btn = ttk.Button(btn_frame, text='Reset Pose to 0',
                                     style='Danger.TButton',
                                     command=self._on_reset_pose_click)
        self.reset_btn.pack(side=tk.LEFT, padx=4, pady=4)

        self.status = tk.StringVar(value='idle')
        ttk.Label(btn_frame, textvariable=self.status, anchor='w').pack(side=tk.LEFT, padx=12)

        self.fig = Figure(figsize=(11, 4.5), dpi=100)
        self.fig.patch.set_facecolor(theme.BG)
        self.ax_pos = self.fig.add_subplot(1, 2, 1)
        self.ax_vel = self.fig.add_subplot(1, 2, 2)
        self.ax_pos.set_title(titles[0])
        self.ax_vel.set_title(titles[1])
        self.ax_pos.set_xlabel('t [s]')
        self.ax_vel.set_xlabel('t [s]')

        for ax in (self.ax_pos, self.ax_vel):
            ax.set_facecolor('white')
            ax.grid(True, color=theme.PLOT_GRID, linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_color(theme.PLOT_SPINE)
            ax.tick_params(colors=theme.TEXT_MUTED, labelsize=8)

        self.pos_lines = [
            self.ax_pos.plot([], [], color=self.colors[i], label=self.labels[i])[0]
            for i in range(n_channels)
        ]
        self.vel_lines = [
            self.ax_vel.plot([], [], color=self.colors[i], label=self.labels[i])[0]
            for i in range(n_channels)
        ]
        self.ax_pos.legend(loc='upper right', fontsize=8, frameon=False)
        self.ax_vel.legend(loc='upper right', fontsize=8, frameon=False)
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        toolbar_frame = ttk.Frame(self)
        toolbar_frame.pack(side=tk.TOP, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

    # ------------------------------------------------------------------
    # Called from the WORKER thread (the control loop)
    # ------------------------------------------------------------------
    def push(self, t, pos, vel):
        self.q.put(('data', t, list(pos), list(vel)))

    def done(self, note=None):
        """note: optional extra text appended to the final status line."""
        self.q.put(('done', note, None, None))

    def info(self, msg):
        """Show a status message (safe to call from the worker thread)."""
        self.q.put(('info', msg, None, None))

    def error(self, msg):
        """Show an error; it stays visible after the run ends."""
        self.q.put(('error', msg, None, None))

    def stop_requested(self):
        return self.stop_event.is_set()

    def paused(self):
        return self.pause_event.is_set()

    def loop_enabled(self):
        return self.loop_var.get()

    def loop_count(self):
        """None means loop indefinitely (blank or invalid entry, or 0)."""
        txt = self.loop_count_var.get().strip()
        if not txt:
            return None
        try:
            n = int(txt)
        except ValueError:
            return None
        return n if n > 0 else None

    def loop_overlap(self):
        """Seconds the next loop pass starts before the current one finishes.
        0 (default/blank/invalid) means a hard reset -- no overlap."""
        txt = self.loop_overlap_var.get().strip()
        try:
            v = float(txt)
        except ValueError:
            return 0.0
        return max(0.0, v)

    def set_target(self, target, args=(), kwargs=None):
        self.target = target
        self.target_args = args
        self.target_kwargs = kwargs or {}

    def run_once(self, target, status=None):
        """Start a one-off run of `target` (same Stop/Pause/plot as Start)
        without changing what the Start button runs."""
        prev = (self.target, self.target_args, self.target_kwargs)
        self.target, self.target_args, self.target_kwargs = target, (), {}
        try:
            self._on_start()
        finally:
            self.target, self.target_args, self.target_kwargs = prev
        if status:
            self.status.set(status)

    # ------------------------------------------------------------------
    # Start / Stop
    # ------------------------------------------------------------------
    def _on_start(self):
        if self.target is None:
            self.status.set('no target set')
            return
        if self._worker is not None and self._worker.is_alive():
            return
        if self.before_start and not self.before_start():
            return

        self.stop_event.clear()
        self.pause_event.clear()
        self._finished.clear()
        self._error = None
        self.t.clear()
        for series in self.pos:
            series.clear()
        for series in self.vel:
            series.clear()
        for line in self.pos_lines + self.vel_lines:
            line.set_data([], [])
        self.ax_pos.relim(); self.ax_pos.autoscale_view()
        self.ax_vel.relim(); self.ax_vel.autoscale_view()
        self.canvas.draw_idle()

        self.status.set('running...')
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.pause_btn.config(state=tk.NORMAL, text='Pause')
        self.reset_btn.config(state=tk.DISABLED)
        self.home_btn.config(state=tk.DISABLED)
        if self.on_run_state:
            self.on_run_state('running')

        self._worker = threading.Thread(
            target=self.target,
            args=(self,) + tuple(self.target_args),
            kwargs=self.target_kwargs,
            daemon=True,
        )
        self._worker.start()
        self.after(self.refresh_ms, self._drain_queue)

    def _on_stop(self):
        self.stop_event.set()
        self.status.set('stopping...')
        self.stop_btn.config(state=tk.DISABLED)
        self.pause_btn.config(state=tk.DISABLED)

    def _on_pause_toggle(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_btn.config(text='Pause')
            self.status.set('running...')
        else:
            self.pause_event.set()
            self.pause_btn.config(text='Resume')
            self.status.set('paused')

    def _on_reset_pose_click(self):
        if self.on_reset_pose:
            self.on_reset_pose()

    def _drain_queue(self):
        updated = False
        try:
            while True:
                kind, t, pos, vel = self.q.get_nowait()
                if kind == 'info':
                    self.status.set(t)
                    continue
                if kind == 'error':
                    self._error = t
                    self.status.set(t)
                    continue
                if kind == 'done':
                    self._finished.set()
                    if self._error:
                        text = self._error + ' -- run ended'
                    else:
                        text = 'stopped by user' if self.stop_event.is_set() else 'finished'
                    if t:
                        text += f'  ({t})'
                    self.status.set(text)
                    self.start_btn.config(state=tk.NORMAL)
                    self.stop_btn.config(state=tk.DISABLED)
                    self.pause_btn.config(state=tk.DISABLED, text='Pause')
                    self.pause_event.clear()
                    self.reset_btn.config(state=tk.NORMAL)
                    self.home_btn.config(state=tk.NORMAL)
                    if self.on_run_state:
                        self.on_run_state('idle')
                    continue
                self.t.append(t)
                for i in range(self.n_channels):
                    self.pos[i].append(pos[i])
                    self.vel[i].append(vel[i])
                updated = True
        except queue.Empty:
            pass

        if updated:
            self._redraw()

        if not self._finished.is_set():
            self.after(self.refresh_ms, self._drain_queue)

    def _redraw(self):
        for i in range(self.n_channels):
            self.pos_lines[i].set_data(self.t, self.pos[i])
            self.vel_lines[i].set_data(self.t, self.vel[i])
        for ax in (self.ax_pos, self.ax_vel):
            ax.relim()
            ax.autoscale_view()
        self.canvas.draw_idle()
