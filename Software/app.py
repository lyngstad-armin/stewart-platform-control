"""
app.py
Multi-page trajectory app.

  Live View      : Start/Stop + live plot of the combined timeline
  SpaceMouse     : live 6-DOF jogging with a SpaceMouse (pyspacemouse),
                    per-axis speed/box limits and per-leg extension limits
  Waves          : live seeded, Froude-scaled JONSWAP sea state with a
                    response factor per DoF, centred on the current pose

Top bar: serial port picker + "Dry run" (no hardware: packets are encoded and
decoded like the firmware would, but nothing is sent, and the pose is kept
in last_pose_dry.json so the real last_pose.json is never touched).
  Timeline       : add trajectories, drag any block to any start time
                    (free positioning, overlaps allowed)
  Trajectory N   : one tab per added trajectory, 6 sliders for 'd'
                    (v_max/a_max/j_max locked, from the Axis Limits tab)
  Axis Limits    : shared v_max/a_max/j_max for all X axes and all R axes

Requires:  pip install sv-ttk   (falls back to a built-in theme if absent)
           pip install pyspacemouse   (only needed for the SpaceMouse tab)

Run this file directly:  python app.py
"""

import json
import os
import shutil
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

import numpy as np

import SPIK
import Rotation as R
from COMMAND import Command
from dry_serial import DryCommand
import dry_serial
from enc_link import EncCommand, EncoderModel, EncoderFault, forward_kinematics, magnet_text

import theme
import model
from model import new_trajectory_spec, build_multiaxis, timeline_span, sample_timeline
from live_view_panel import LiveViewPanel
from spacemouse_panel import SpaceMousePanel
from wave_panel import WavePanel
from encoder_panel import EncoderPanel

PIXELS_PER_SEC = 60
ROW_HEIGHT = 46
#FACTOR = 816.6 # OLD PLATFORM 816.6 (Pancake Stewart)
FACTOR = 96 # NEW PLATFORM, SIXTEM 0.1
FREQDT = 80
DT = 1/FREQDT
STEP_CAP = 2**14 - 1     # 14-bit speed field in the MOTOR packet

DEFAULT_PORT = 'COM6'
POSE_FILE = 'last_pose.json'
DRY_POSE_FILE = 'last_pose_dry.json'   # dry runs never touch the real pose
ENC_CAL_FILE = 'encoder_cal.json'
DRY_ENC_CAL_FILE = 'encoder_cal_dry.json'
COUNTS_PER_REV = 4096
CAL_MOVE_MM = 3.0          # calibration: each leg out this far and back
STEPS_PER_REV = 400        # motor steps per turn as driven -- calibration compares
CAL_SPEED_MM_S = 5.0

PRESETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'presets')


def _rounded_rect_points(x0, y0, x1, y1, radius=8):
    """Flat point list for a rounded-rect polygon (smooth=True on create_polygon
    turns the corners into curves). Radius is clamped to the block's own size
    so short/narrow blocks don't produce a malformed shape."""
    radius = max(2, min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    return [
        x0 + radius, y0,
        x1 - radius, y0,
        x1, y0,
        x1, y0 + radius,
        x1, y1 - radius,
        x1, y1,
        x1 - radius, y1,
        x0 + radius, y1,
        x0, y1,
        x0, y1 - radius,
        x0, y0 + radius,
        x0, y0,
    ]


# ----------------------------------------------------------------------
# Per-trajectory tab: 6 vertical sliders (one per axis) bound to spec['d'],
# each paired with an editable text entry for exact values.
# ----------------------------------------------------------------------
class TrajectoryTab(ttk.Frame):
    SLIDER_LENGTH = 240

    def __init__(self, master, spec, on_change, on_remove):
        super().__init__(master)
        self.spec = spec
        self.on_change = on_change
        self.on_remove = on_remove
        self.scales = []
        self.entries = []
        self.limit_labels = []   # per-axis Label showing v/a/j, refreshed on Apply
        self.axis_defaults = model.axis_defaults()

        header = ttk.Frame(self)
        header.pack(fill=tk.X, padx=16, pady=(12, 0))

        swatch = tk.Canvas(header, width=18, height=18, highlightthickness=0)
        swatch.create_oval(2, 2, 16, 16, fill=theme.block_color(spec['id']),
                            outline=theme.BORDER)
        swatch.pack(side=tk.LEFT, padx=(0, 8))

        self.remove_btn = ttk.Button(header, text='\U0001F5D1 Remove Trajectory',
                                      style='Danger.TButton',
                                      command=lambda: self.on_remove(self.spec))
        self.remove_btn.pack(side=tk.LEFT)

        axes_frame = ttk.Frame(self)
        axes_frame.pack(fill=tk.BOTH, expand=1, padx=16, pady=16)

        for i, axis in enumerate(self.axis_defaults):
            # Boxed slider group -- a LabelFrame titled with the axis name
            # visually groups the limits label, fader, and value entry.
            col = ttk.LabelFrame(axes_frame, text=axis['label'], padding=8)
            col.grid(row=0, column=i, padx=14, sticky='n')

            limit_label = ttk.Label(col, text=self._limits_text(axis),
                                     font=('TkDefaultFont', 7),
                                     foreground='#666', justify=tk.CENTER)
            limit_label.pack(pady=(0, 6))
            self.limit_labels.append(limit_label)

            ttk.Label(col, text=f"{axis['d_max']:g}", font=('TkDefaultFont', 7)).pack()

            # Vertical fader: top = d_max, bottom = d_min (up = larger value).
            scale = ttk.Scale(col, from_=axis['d_max'], to=axis['d_min'],
                               orient=tk.VERTICAL, length=self.SLIDER_LENGTH,
                               value=spec['d'][i],
                               command=lambda v, i=i: self._on_scale(i, v))
            scale.pack(pady=4)

            ttk.Label(col, text=f"{axis['d_min']:g}", font=('TkDefaultFont', 7)).pack()

            # Interactable text box: type an exact value, Enter/blur commits it.
            entry = ttk.Entry(col, width=8, justify=tk.CENTER)
            entry.insert(0, f"{spec['d'][i]:.3f}")
            entry.bind('<Return>', lambda e, i=i: self._on_entry(i))
            entry.bind('<FocusOut>', lambda e, i=i: self._on_entry(i))
            entry.pack(pady=(8, 0))

            self.scales.append(scale)
            self.entries.append(entry)

    @staticmethod
    def _limits_text(axis):
        return f"v={axis['v_max']:g}\na={axis['a_max']:g}\nj={axis['j_max']:g}"

    def refresh_limits(self):
        """Called after the Axis Limits tab changes X/R group settings --
        updates the displayed v/a/j text (d ranges are unaffected)."""
        self.axis_defaults = model.axis_defaults()
        for i, label in enumerate(self.limit_labels):
            label.config(text=self._limits_text(self.axis_defaults[i]))

    def _on_scale(self, i, value):
        v = float(value)
        self.spec['d'][i] = v
        entry = self.entries[i]
        entry.delete(0, tk.END)
        entry.insert(0, f"{v:.3f}")
        self.on_change(self.spec)

    def _on_entry(self, i):
        axis = self.axis_defaults[i]
        entry = self.entries[i]
        try:
            v = float(entry.get())
        except ValueError:
            v = self.spec['d'][i]
        v = max(axis['d_min'], min(axis['d_max'], v))

        self.spec['d'][i] = v
        entry.delete(0, tk.END)
        entry.insert(0, f"{v:.3f}")
        self.scales[i].set(v)
        self.on_change(self.spec)

    def set_enabled(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        for scale in self.scales:
            scale.config(state=state)
        for entry in self.entries:
            entry.config(state=state)
        self.remove_btn.config(state=state)


# ----------------------------------------------------------------------
# Timeline tab: scrollable canvas with one draggable block per trajectory
# ----------------------------------------------------------------------
class TimelineTab(ttk.Frame):
    def __init__(self, master, on_add, on_save_as, on_open,
                 on_save_preset, on_load_preset, on_delete_preset):
        super().__init__(master)
        self.on_add = on_add
        self.on_save_as = on_save_as
        self.on_open = on_open
        self.on_save_preset = on_save_preset
        self.on_load_preset = on_load_preset
        self.on_delete_preset = on_delete_preset
        self.locked = False

        self.specs = {}    # spec_id -> spec dict
        self.built = {}    # spec_id -> cached MultiAxisTrajectory
        self.rows = {}     # spec_id -> row index
        self.blocks = {}   # spec_id -> canvas polygon item id
        self.labels = {}   # spec_id -> canvas text item id (name)
        self.start_labels = {}  # spec_id -> canvas text item id (start time)
        self.end_labels = {}    # spec_id -> canvas text item id (end time)

        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X)

        row1 = ttk.Frame(top)
        row1.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(row1, text='+ Add Trajectory', style='Accent.TButton',
                   command=self.on_add).pack(side=tk.LEFT, padx=6, pady=6)
        ttk.Separator(row1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)
        ttk.Button(row1, text='Save As...', command=self.on_save_as).pack(
            side=tk.LEFT, padx=2, pady=6)
        ttk.Button(row1, text='Open...', command=self.on_open).pack(
            side=tk.LEFT, padx=2, pady=6)
        self.hint = ttk.Label(row1, text='Drag a block to reposition its start time.',
                               foreground=theme.TEXT_MUTED)
        self.hint.pack(side=tk.LEFT, padx=12)

        row2 = ttk.Frame(top)
        row2.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(row2, text='Preset:').pack(side=tk.LEFT, padx=(6, 2), pady=(0, 6))
        self.preset_var = tk.StringVar(value='')
        self.preset_combo = ttk.Combobox(row2, textvariable=self.preset_var, width=18,
                                          state='readonly')
        self.preset_combo.pack(side=tk.LEFT, padx=2, pady=(0, 6))
        ttk.Button(row2, text='Load', command=self._on_load_preset_click).pack(
            side=tk.LEFT, padx=2, pady=(0, 6))
        ttk.Button(row2, text='Save as preset', command=self.on_save_preset).pack(
            side=tk.LEFT, padx=2, pady=(0, 6))
        ttk.Button(row2, text='Delete', style='Danger.TButton',
                   command=self._on_delete_preset_click).pack(side=tk.LEFT, padx=2, pady=(0, 6))

        # Fixed-size viewport + scrollbars, over a canvas whose scrollregion
        # grows to fit content -- blocks dragged far in either direction are
        # never clipped, and the window itself never has to resize.
        container = ttk.Frame(self)
        container.pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(container, bg=theme.CANVAS_BG, highlightthickness=0)
        vbar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=self.canvas.yview)
        hbar = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        self.canvas.grid(row=0, column=0, sticky='nsew')
        vbar.grid(row=0, column=1, sticky='ns')
        hbar.grid(row=1, column=0, sticky='ew')

        self._drag = None  # (spec_id, start_canvas_x, start_offset)
        self.canvas.bind('<ButtonPress-1>', self._on_press)
        self.canvas.bind('<B1-Motion>', self._on_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_release)

        # Mouse-wheel scrolling: vertical by default, horizontal with Shift.
        self.canvas.bind('<MouseWheel>', lambda e: self.canvas.yview_scroll(
            -1 if e.delta > 0 else 1, 'units'))
        self.canvas.bind('<Shift-MouseWheel>', lambda e: self.canvas.xview_scroll(
            -1 if e.delta > 0 else 1, 'units'))
        self.canvas.bind('<Button-4>', lambda e: self.canvas.yview_scroll(-1, 'units'))
        self.canvas.bind('<Button-5>', lambda e: self.canvas.yview_scroll(1, 'units'))

        self._update_scrollregion()

    def set_locked(self, locked):
        self.locked = locked

    def refresh_presets(self, names):
        self.preset_combo['values'] = names
        if names and self.preset_var.get() not in names:
            self.preset_var.set(names[0])
        elif not names:
            self.preset_var.set('')

    def _on_load_preset_click(self):
        name = self.preset_var.get()
        if name:
            self.on_load_preset(name)

    def _on_delete_preset_click(self):
        name = self.preset_var.get()
        if name:
            self.on_delete_preset(name)

    def clear(self):
        self.canvas.delete('all')
        self.specs.clear()
        self.built.clear()
        self.rows.clear()
        self.blocks.clear()
        self.labels.clear()
        self.start_labels.clear()
        self.end_labels.clear()
        self._update_scrollregion()

    def add_trajectory(self, spec, mat):
        self.specs[spec['id']] = spec
        self.built[spec['id']] = mat
        self._renumber_rows()

    def update_trajectory(self, spec_id, mat):
        self.built[spec_id] = mat
        self._draw_block(spec_id)

    def remove_trajectory(self, spec_id):
        for d in (self.blocks, self.labels, self.start_labels, self.end_labels):
            item = d.pop(spec_id, None)
            if item is not None:
                self.canvas.delete(item)
        self.specs.pop(spec_id, None)
        self.built.pop(spec_id, None)
        self.rows.pop(spec_id, None)
        self._renumber_rows()

    def _renumber_rows(self):
        # Re-derive row order from scratch whenever the set of trajectories
        # changes (add or remove), so removing one never leaves a gap or
        # collides with a later addition reusing the same row.
        self.rows = {spec_id: idx for idx, spec_id in enumerate(sorted(self.specs.keys()))}
        for spec_id in self.specs:
            self._draw_block(spec_id)
        self._update_scrollregion()

    def _update_scrollregion(self):
        # Content-driven canvas size: grows to fit whatever's been dragged
        # or added, with a comfortable minimum so it never feels cramped.
        max_x = 900.0
        max_y = 420.0
        for spec_id, spec in self.specs.items():
            mat = self.built.get(spec_id)
            if mat is None:
                continue
            max_x = max(max_x, (spec['offset'] + mat.total_duration) * PIXELS_PER_SEC + 140)
        if self.rows:
            max_y = max(max_y, (max(self.rows.values()) + 1) * ROW_HEIGHT + 60)
        self.canvas.configure(scrollregion=(0, 0, max_x, max_y))
        self._draw_ruler(max_x)

    def _draw_ruler(self, width):
        self.canvas.delete('ruler')
        for sec in range(0, int(width // PIXELS_PER_SEC) + 2):
            x = sec * PIXELS_PER_SEC
            self.canvas.create_line(x, 0, x, 6000, fill=theme.RULER_LINE, tags='ruler')
            self.canvas.create_text(x + 2, 4, text=f'{sec}s', anchor='nw',
                                     fill=theme.RULER_TEXT, font=('TkDefaultFont', 7),
                                     tags='ruler')
        self.canvas.tag_lower('ruler')

    def _draw_block(self, spec_id):
        spec = self.specs[spec_id]
        mat = self.built[spec_id]
        row = self.rows[spec_id]
        x0 = spec['offset'] * PIXELS_PER_SEC
        x1 = x0 + mat.total_duration * PIXELS_PER_SEC
        y0 = row * ROW_HEIGHT + 20
        y1 = y0 + ROW_HEIGHT - 8
        color = theme.block_color(spec_id)

        if spec_id in self.blocks:
            self.canvas.coords(self.blocks[spec_id], *_rounded_rect_points(x0, y0, x1, y1))
            self.canvas.coords(self.labels[spec_id], x0 + 10, (y0 + y1) / 2)
            self.canvas.coords(self.start_labels[spec_id], x0, y0 - 11)
            self.canvas.itemconfig(self.start_labels[spec_id], text=f'{spec["offset"]:.2f}s')
            self.canvas.coords(self.end_labels[spec_id], x1, y0 - 11)
            self.canvas.itemconfig(
                self.end_labels[spec_id],
                text=f'{spec["offset"] + mat.total_duration:.2f}s')
        else:
            # Rounded bounding box: per-trajectory fill color + a distinct
            # dark border so overlapping blocks (free positioning allows
            # overlap) stay visually separable, plus start/end time labels.
            rect = self.canvas.create_polygon(
                *_rounded_rect_points(x0, y0, x1, y1), fill=color,
                outline=theme.BORDER, width=2, smooth=True,
                tags=('block', f'block-{spec_id}'))
            label = self.canvas.create_text(
                x0 + 10, (y0 + y1) / 2, text=spec['name'], anchor='w',
                fill=theme.BORDER, font=('TkDefaultFont', 9, 'bold'),
                tags=(f'block-{spec_id}',))
            start_lbl = self.canvas.create_text(
                x0, y0 - 11, text=f'{spec["offset"]:.2f}s', anchor='w',
                font=('TkDefaultFont', 7), fill=theme.TEXT_MUTED, tags=(f'block-{spec_id}',))
            end_lbl = self.canvas.create_text(
                x1, y0 - 11, text=f'{spec["offset"] + mat.total_duration:.2f}s', anchor='e',
                font=('TkDefaultFont', 7), fill=theme.TEXT_MUTED, tags=(f'block-{spec_id}',))
            self.blocks[spec_id] = rect
            self.labels[spec_id] = label
            self.start_labels[spec_id] = start_lbl
            self.end_labels[spec_id] = end_lbl
        self._update_scrollregion()

    def _spec_id_at(self, x, y):
        items = self.canvas.find_overlapping(x - 1, y - 1, x + 1, y + 1)
        for item in reversed(items):  # topmost drawn item first
            for t in self.canvas.gettags(item):
                if t.startswith('block-'):
                    return int(t.split('-')[1])
        return None

    def _on_press(self, event):
        if self.locked:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        spec_id = self._spec_id_at(x, y)
        if spec_id is None:
            return
        self._drag = (spec_id, x, self.specs[spec_id]['offset'])

    def _on_drag(self, event):
        if self.locked or self._drag is None:
            return
        spec_id, start_x, start_offset = self._drag
        x = self.canvas.canvasx(event.x)
        dx = x - start_x
        new_offset = max(0.0, start_offset + dx / PIXELS_PER_SEC)
        self.specs[spec_id]['offset'] = new_offset
        self._draw_block(spec_id)

    def _on_release(self, event):
        self._drag = None


# ----------------------------------------------------------------------
# Axis Limits tab: one shared v_max/a_max/j_max for all X axes, another
# shared set for all R axes. d ranges stay fixed (model.D_LIMITS), only
# these three limits are grouped/editable here.
# ----------------------------------------------------------------------
class SettingsTab(ttk.Frame):
    def __init__(self, master, on_apply):
        super().__init__(master)
        self.on_apply = on_apply
        self.vars = {}      # (group, field) -> StringVar
        self.entries = {}   # (group, field) -> Entry

        ttk.Label(
            self, foreground=theme.TEXT_MUTED, wraplength=560, justify=tk.LEFT,
            text=('One shared speed / acceleration / jerk limit applies to all '
                  'three X axes, and a separate shared set applies to all three '
                  'R axes. Displacement (d) ranges per axis are unaffected -- '
                  'only these three limits are grouped. Changing these rebuilds '
                  'every trajectory currently on the Timeline (their durations '
                  'may change).')
        ).pack(fill=tk.X, padx=16, pady=(16, 8))

        groups_frame = ttk.Frame(self)
        groups_frame.pack(fill=tk.X, padx=16, pady=8)

        for col, (group, axes_desc) in enumerate([('X', 'X1, X2, X3'), ('R', 'R1, R2, R3')]):
            box = ttk.LabelFrame(groups_frame, text=f'{group} axes ({axes_desc})', padding=12)
            box.grid(row=0, column=col, padx=12, sticky='n')

            for field in ('v_max', 'a_max', 'j_max'):
                row = ttk.Frame(box)
                row.pack(fill=tk.X, pady=4)
                ttk.Label(row, text=field, width=8).pack(side=tk.LEFT)
                var = tk.StringVar()
                entry = ttk.Entry(row, textvariable=var, width=10)
                entry.pack(side=tk.LEFT)
                self.vars[(group, field)] = var
                self.entries[(group, field)] = entry

        btn_row = ttk.Frame(self)
        btn_row.pack(fill=tk.X, padx=16, pady=12)
        self.apply_btn = ttk.Button(btn_row, text='Apply', style='Accent.TButton',
                                     command=self._on_apply_click)
        self.apply_btn.pack(side=tk.LEFT)
        self.note = ttk.Label(btn_row, text='', foreground=theme.TEXT_MUTED)
        self.note.pack(side=tk.LEFT, padx=12)

        self.refresh_from_model()

    def refresh_from_model(self):
        for group in ('X', 'R'):
            limits = model.get_group_limits(group)
            for field in ('v_max', 'a_max', 'j_max'):
                self.vars[(group, field)].set(f"{limits[field]:g}")
        self.note.config(text='')

    def _on_apply_click(self):
        parsed = {}
        for group in ('X', 'R'):
            try:
                v = float(self.vars[(group, 'v_max')].get())
                a = float(self.vars[(group, 'a_max')].get())
                j = float(self.vars[(group, 'j_max')].get())
            except ValueError:
                messagebox.showerror(
                    'Invalid value', f'{group} axes: v_max/a_max/j_max must all be numbers.')
                return
            if v <= 0 or a <= 0 or j <= 0:
                messagebox.showerror(
                    'Invalid value', f'{group} axes: values must be positive.')
                return
            parsed[group] = (v, a, j)
        self.on_apply(parsed)
        self.note.config(text='Applied.')

    def set_enabled(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        for entry in self.entries.values():
            entry.config(state=state)
        self.apply_btn.config(state=state)


# ----------------------------------------------------------------------
# App shell
# ----------------------------------------------------------------------
class TrajectoryApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Multi-Axis Trajectory Studio')
        theme.apply_theme(root)
        os.makedirs(PRESETS_DIR, exist_ok=True)

        # -- hardware setup, mirrors multiaxis_tester_live.py --

        #Old platform
        # base = height 0, fleet 16.4, radius 106.2, offset -30)
        # end = height 94, fleet 16.4, radius 106.2, offset 30)

        self.base = SPIK.Joints(height=0, fleet=36.06/2, radius=161.5, offset=-30).create()
        self.end = SPIK.Joints(height = 166.9, fleet=32.3/2, radius=108, offset=30).create()
        self.Platform = SPIK.StewartPlatform(self.base, self.end, joint_height=0)
        self.R1 = R.R(axis=1, deg=False)
        self.R2 = R.R(axis=2, deg=False)
        self.R3 = R.R(axis=3, deg=False)

        self._home_legs = np.asarray(self._legs_at([0.0] * 6), float)
        # one encoder model per mode, so dry runs never touch the real calibration
        self._enc_models = {False: EncoderModel(ENC_CAL_FILE, self._home_legs),
                            True: EncoderModel(DRY_ENC_CAL_FILE, self._home_legs)}
        self._enc_on = False

        self.timeline = []   # list of spec dicts, in add-order
        self.built = {}      # spec_id -> cached MultiAxisTrajectory
        self._next_id = 0

        self._build_connection_bar()

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=1)

        self.live_panel = LiveViewPanel(
            self.notebook, n_channels=6,
            labels=['Leg1', 'Leg2', 'Leg3', 'Leg4', 'Leg5', 'Leg6'],
            colors=['red', 'blue', 'green', 'orange', 'gold', 'black'],
            titles=('Leg Position', 'Leg Velocity'),
            target=self._control_loop,
            on_run_state=self._on_run_state,
            on_reset_pose=self._reset_pose,
            on_return_zero=self._return_to_zero,
            before_start=self._enc_pre_run,
        )
        self.notebook.add(self.live_panel, text='Live View')

        self.sm_panel = SpaceMousePanel(
            self.notebook,
            legs_fn=self._legs_at,
            home_legs=self._legs_at([0.0] * 6),
            make_serial=self._make_serial,
            factor=FACTOR, dt=DT,
            pose_file=self._pose_file,
            on_run_state=self._on_sm_run_state,
            on_reset_pose=self._reset_pose,
            on_return_zero=self._return_to_zero,
            before_start=self._enc_pre_run,
        )
        self.notebook.add(self.sm_panel, text='SpaceMouse')
        self._home_after_sm = False
        self._busy = set()      # which tabs are driving the platform right now

        self.wave_panel = WavePanel(
            self.notebook,
            platform=self.Platform,
            legs_fn=self._legs_at,
            make_serial=self._make_serial,
            factor=FACTOR, dt=DT,
            pose_file=self._pose_file,
            limits_fn=self._leg_limits,
            on_run_state=self._on_wave_run_state,
            before_start=self._enc_pre_run,
        )
        self.notebook.add(self.wave_panel, text='Waves')

        self.enc_panel = EncoderPanel(
            self.notebook,
            model_fn=lambda: self.enc_model,
            open_link=self._enc_open_link,
            prepare=self._enc_monitor_prepare,
            on_set_home=self._enc_set_home,
            on_calibrate=self._enc_calibrate,
            set_busy=lambda on: self._set_busy('monitor', on),
        )
        self.notebook.add(self.enc_panel, text='Encoders')

        self.timeline_tab = TimelineTab(
            self.notebook, on_add=self.add_trajectory,
            on_save_as=self._save_as, on_open=self._open,
            on_save_preset=self._save_preset, on_load_preset=self._load_preset,
            on_delete_preset=self._delete_preset,
        )
        self.notebook.add(self.timeline_tab, text='Timeline')
        self._refresh_presets()

        self.settings_tab = SettingsTab(self.notebook, on_apply=self._on_group_limits_applied)
        self.notebook.add(self.settings_tab, text='Axis Limits')

        self.trajectory_tabs = {}   # spec_id -> TrajectoryTab
        self.root.after(300, self._enc_tick)

    # -- Connection / dry run --------------------------------------------
    def _build_connection_bar(self):
        bar = ttk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(4, 0))
        ttk.Label(bar, text='Serial port:').pack(side=tk.LEFT)
        self.port_var = tk.StringVar(value=DEFAULT_PORT)
        self.port_combo = ttk.Combobox(bar, textvariable=self.port_var, width=12)
        self.port_combo.pack(side=tk.LEFT, padx=(4, 2))
        self.refresh_btn = ttk.Button(bar, text='\u21bb', width=3, command=self._refresh_ports)
        self.refresh_btn.pack(side=tk.LEFT)
        self.port_hint = ttk.Label(bar, text='', foreground=theme.TEXT_MUTED)
        self.port_hint.pack(side=tk.LEFT, padx=(6, 12))
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)
        self.dry_var = tk.BooleanVar(value=False)
        self.dry_chk = ttk.Checkbutton(bar, text='Dry run (no hardware)',
                                       variable=self.dry_var, command=self._on_conn_change)
        self.dry_chk.pack(side=tk.LEFT, padx=8)
        self.dry_badge = tk.Label(bar, text='', font=('TkDefaultFont', 9, 'bold'))
        self.dry_badge.pack(side=tk.LEFT)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        self.enc_var = tk.BooleanVar(value=False)
        self.enc_chk = ttk.Checkbutton(bar, text='Encoders', variable=self.enc_var,
                                       command=self._on_conn_change)
        self.enc_chk.pack(side=tk.LEFT)
        self.cl_var = tk.BooleanVar(value=True)
        self.cl_chk = ttk.Checkbutton(bar, text='Closed loop', variable=self.cl_var,
                                      command=self._on_conn_change)
        self.cl_chk.pack(side=tk.LEFT, padx=(6, 4))
        self.enc_lbl = ttk.Label(bar, text='', foreground=theme.TEXT_MUTED)
        self.enc_lbl.pack(side=tk.LEFT, padx=4)

        # Plain attributes the worker threads read (Tk variables must only be
        # touched from the GUI thread). The controls are disabled during a run,
        # so these can't change under a running loop.
        self._dry = False
        self._port = DEFAULT_PORT
        self._ports_seen = []
        self.port_var.trace_add('write', lambda *a: self._on_conn_change())
        self._refresh_ports()

    def _refresh_ports(self):
        try:
            from serial.tools import list_ports
            ports = sorted(p.device for p in list_ports.comports())
        except Exception:
            ports = []
        self.port_combo['values'] = ports
        self._ports_seen = ports
        self._on_conn_change()

    def _on_conn_change(self):
        self._dry = bool(self.dry_var.get())
        self._port = self.port_var.get().strip()
        self._enc_on = bool(self.enc_var.get())
        for m in self._enc_models.values():
            m.closed_loop = self._enc_on and bool(self.cl_var.get())
        if self._dry:
            self.port_hint.config(text='not used in dry run', foreground=theme.TEXT_MUTED)
            self.dry_badge.config(text=' DRY RUN ', fg='white', bg='#d97706')
        else:
            self.dry_badge.config(text='', bg=self.root.cget('bg'))
            if self._port in self._ports_seen:
                self.port_hint.config(text='present', foreground='#15803d')
            else:
                found = ', '.join(self._ports_seen) or 'none'
                self.port_hint.config(text=f'not found (ports: {found})',
                                      foreground=theme.DANGER)

    def _set_conn_enabled(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        self.port_combo.config(state=state)
        self.refresh_btn.config(state=state)
        self.dry_chk.config(state=state)
        self.enc_chk.config(state=state)
        self.cl_chk.config(state=state)

    def _make_serial(self):
        """Real Command on the chosen port, or a DryCommand. Raises on a
        missing/busy port -- callers report it and end the run cleanly."""
        if self._dry:
            if self._enc_on:
                return dry_serial.make_dry_enc(self.enc_model)
            return DryCommand()
        if not self._port:
            raise RuntimeError('no serial port selected')
        if self._enc_on:
            return EncCommand(self._port, self.enc_model)
        return Command(port=self._port)

    # -- Encoders ---------------------------------------------------------
    @property
    def enc_model(self):
        return self._enc_models[self._dry]

    def _read_pose_file(self):
        path = self._pose_file()
        with open(path) as f:
            pose = np.array([float(x) for x in json.load(f)], float)
        if pose.shape != (6,):
            raise ValueError('expected 6 values')
        return pose, path

    def _write_pose_file(self, pose):
        with open(self._pose_file(), 'w') as f:
            json.dump([float(x) for x in pose], f)

    def _enc_open_link(self):
        """A link that can read the encoders, whether or not Encoders is ticked."""
        if self._dry:
            try:
                pose, _ = self._read_pose_file()
            except (OSError, ValueError):
                pose = np.zeros(6)
            dry_serial.SIM.ensure_legs(self._legs_at(pose))   # the simulated legs start there
            return dry_serial.make_dry_enc(self.enc_model)
        if not self._port:
            raise RuntimeError('no serial port selected')
        return EncCommand(self._port, self.enc_model)

    def _enc_read(self):
        """Open the link, take one encoder frame, close. GUI thread, no run active."""
        ser = self._enc_open_link()
        try:
            f = ser.wait_frame()
            try:
                self._last_diag = ser.read_diag()
            except Exception:
                self._last_diag = None
            return f
        finally:
            ser.close_reader()
            try:
                ser.ser.close()
            except Exception:
                pass

    def _enc_bad_text(self, status, diag=None):
        """Which legs the Pico flagged, and why (from its diagnostics)."""
        diag = diag if diag is not None else getattr(self, '_last_diag', None)
        legs = [i for i in range(6) if status >> i & 1]
        if diag is None:
            return ('Encoder trouble on ' + ', '.join(f'Leg{i + 1}' for i in legs)
                    + '. (Old firmware: no details -- copy the new main.py and as5600.py '
                      'to the Pico.)')
        found = [ch for ch in range(8) if diag['found'] >> ch & 1]
        lines = [f'Leg{i + 1}: {magnet_text(diag, i)} (gain {diag["agc"][i]})' for i in legs]
        return ('Encoder trouble:\n' + '\n'.join(lines)
                + f'\n\nAS5600s found on mux channels {found or "none"}. '
                  'The Encoders tab (Monitor) shows this live.')

    def _enc_status(self, msg):
        for panel in (self.live_panel, self.sm_panel, self.wave_panel, self.enc_panel):
            panel.status.set(msg)

    def _enc_pre_run(self):
        """Before any run (and Return to 0): find out where the legs really are
        and make the saved pose agree, so every run starts from the truth.
        Returns False to cancel the start."""
        if not self._enc_on:
            return True
        m = self.enc_model
        if not m.calibrated:
            messagebox.showerror('Encoders', 'Encoders are on but not calibrated.\n\n'
                                 'Put the platform at home and press Calibrate, or untick Encoders.')
            return False
        try:
            counts, session, status, _ = self._enc_read()
            pose, path = self._read_pose_file()
        except Exception as e:
            messagebox.showerror('Encoders', f'Could not read the encoders: {e}')
            return False
        if status:
            messagebox.showerror('Encoders', self._enc_bad_text(status))
            return False
        expected = np.asarray(self._legs_at(pose), float)
        if not m.referenced(session):
            corr, ok = m.snap(counts, session, expected)
            if not ok:
                worst = int(np.argmax(np.abs(corr)))
                messagebox.showerror(
                    'Encoders',
                    f'Can\'t tell where the legs are: Leg{worst + 1} reads {corr[worst]:+.1f} mm '
                    f'from the saved pose ({path}) -- too far to trust the turn count.\n\n'
                    'Move the platform to home by hand (motors off) and press Calibrate.')
                return False
        legs = m.legs(counts)
        pose_meas, res = forward_kinematics(self._legs_at, legs, pose)
        if res > 0.05:
            messagebox.showerror('Encoders', f'Measured leg lengths don\'t form a valid pose '
                                 f'(off by {res:.2f} mm). Check the calibration.')
            return False
        diff = float(np.max(np.abs(legs - expected)))
        if diff > 0.05:
            self._write_pose_file(pose_meas)
            self._enc_status(f'pose corrected from encoders (legs were off by up to {diff:.2f} mm)')
        m.peak = 0.0
        m.corr_total = np.zeros(6)
        return True

    def _enc_monitor_prepare(self):
        """Before Monitor: if calibrated but the turn count isn't pinned down
        (Pico restarted), recover it from the saved pose. Never refuses
        because of the encoders -- Monitor is how you look at a problem."""
        m = self.enc_model
        try:
            counts, session, status, _ = self._enc_read()
        except Exception as e:
            messagebox.showerror('Encoders', f'Could not read the encoders: {e}')
            return False
        if m.calibrated and not m.referenced(session):
            try:
                pose, _ = self._read_pose_file()
                corr, ok = m.snap(counts, session, self._legs_at(pose))
                if not ok:
                    self.enc_panel.status.set('turn count unknown (legs too far from the saved '
                                              'pose) -- showing angles only; use Set home here')
            except (OSError, ValueError):
                pass
        m.corr_total = np.zeros(6)
        return True

    def _enc_set_home(self):
        """The platform is at home right now (e.g. homed by hand): make the
        encoders and the saved pose agree with that. Keeps the calibrated
        directions and mm per turn."""
        if self._busy:
            return
        m = self.enc_model
        if not m.calibrated:
            messagebox.showerror('Set home here', 'Calibrate first -- Set home here only resets '
                                 'the home angle, it needs the directions and mm per turn.')
            return
        mode = ' [DRY RUN]' if self._dry else ''
        if not messagebox.askyesno('Set home here' + mode,
                                   'Is the platform at home right now (every leg at its home '
                                   'length)?\n\nThe encoders will take this as home and the saved '
                                   'pose will be set to 0.'):
            return
        try:
            counts, session, status, _ = self._enc_read()
        except Exception as e:
            messagebox.showerror('Set home here', f'Could not read the encoders: {e}')
            return
        if status:
            messagebox.showerror('Set home here', self._enc_bad_text(status) + '\n\nNot changed.')
            return
        old = list(m.cal['home_raw'])
        m.cal['home_raw'] = [int(c) % COUNTS_PER_REV for c in counts]
        m.save()
        m.reference_at_home(counts, session)
        self._write_pose_file(np.zeros(6))
        moved = [((n - o + COUNTS_PER_REV // 2) % COUNTS_PER_REV - COUNTS_PER_REV // 2)
                 * m.cal['mm_per_rev'][i] * m.cal['sign'][i] / COUNTS_PER_REV for i, (n, o) in enumerate(zip(m.cal['home_raw'], old))]
        self._enc_status('home set here; saved pose = 0 (legs were '
                         + ', '.join(f'{x:+.2f}' for x in moved) + ' mm from the old home)')

    def _enc_post_run(self):
        """After a run: save the pose the encoders measured."""
        m = self.enc_model
        if not (self._enc_on and m.calibrated and m.ref is not None):
            return
        try:
            counts, session, status, _ = self._enc_read()
            pose, _ = self._read_pose_file()
        except Exception as e:
            self._enc_status(f'encoders: could not read after the run ({e})')
            return
        if not m.referenced(session):
            m.ref = None
            self._enc_status('encoders: the Pico restarted -- position re-checked at the next start')
            return
        legs = m.legs(counts)
        pose_meas, res = forward_kinematics(self._legs_at, legs, pose)
        if res < 0.05:
            diff = float(np.max(np.abs(legs - np.asarray(self._legs_at(pose), float))))
            self._write_pose_file(pose_meas)
            if diff > 0.2:
                self.live_panel.status.set(self.live_panel.status.get()
                                           + f'  [encoders: legs ended {diff:.2f} mm from the plan]')

    def _enc_tick(self):
        m = self.enc_model
        if not self._enc_on:
            txt = ''
        elif not m.calibrated:
            txt = 'not calibrated'
        elif m.ref is None:
            txt = 'calibrated (position checked at next start)'
        elif self._busy and time.perf_counter() - m.last_t < 0.5:
            txt = f'legs within {m.dev:.2f} mm (peak {m.peak:.2f})'
        else:
            txt = f'ready (last run peak {m.peak:.2f} mm)'
        if txt and m.closed_loop:
            txt = 'closed loop -- ' + txt
        self.enc_lbl.config(text=txt)
        self.root.after(250, self._enc_tick)

    def _enc_calibrate(self):
        """Platform at home: move each leg out CAL_MOVE_MM and back, one at a
        time, and learn from the encoders each leg's direction, mm per motor
        turn, and that each encoder belongs to the leg it should."""
        if self._busy:
            return
        mode = ' [DRY RUN]' if self._dry else ''
        if not messagebox.askyesno(
                'Calibrate encoders' + mode,
                'The platform must be at home (all legs at their home length) right now.\n\n'
                f'Each leg will move out {CAL_MOVE_MM:g} mm and back, one at a time '
                f'(about {6 * 2 * CAL_MOVE_MM / CAL_SPEED_MM_S + 3:.0f} s).\n\nContinue?'):
            return
        if self._dry:
            dry_serial.SIM.ensure_legs(self._home_legs)
        self._set_busy('calibrate', True)
        self._cal_result = None
        threading.Thread(target=self._enc_cal_worker, daemon=True).start()
        self._enc_status('calibrating encoders...')
        self.root.after(100, self._enc_cal_wait)

    def _enc_cal_wait(self):
        if self._cal_result is None:
            self.root.after(100, self._enc_cal_wait)
            return
        self._set_busy('calibrate', False)
        ok, text = self._cal_result
        self._enc_status('encoders calibrated' if ok else 'encoder calibration failed')
        (messagebox.showinfo if ok else messagebox.showerror)('Calibrate encoders', text)

    def _enc_cal_worker(self):
        m = self.enc_model
        ser = None
        m.raw_mode = True             # see the encoders in the Pico's order, to learn it
        try:
            ser = self._enc_open_link()
            ser.ON()

            def frame():
                time.sleep(0.15)                # let the leg settle
                return ser.wait_frame()

            def move(leg, direction, mm):
                # The distance is what was actually commanded: step rate x the
                # time between the first packet and the stop packet (the loop
                # can't stop exactly on time, and the scale is only as good as
                # this number).
                # Both timestamps are taken the same way, right before the
                # packet goes out, so any fixed delay cancels.
                sps = int(round(CAL_SPEED_MM_S * FACTOR))
                speeds = [sps if i == leg else 0 for i in range(6)]
                t_start = None
                dur = mm / CAL_SPEED_MM_S
                while True:
                    ser.pack_on([1 if x else 0 for x in speeds])
                    ser.pack_dir([direction] * 6)
                    ser.pack_speed(speeds)
                    t = time.perf_counter()
                    if t_start is not None and t - t_start >= dur:
                        break
                    ser.send_command(0x12)          # just MOTOR, no READ in between
                    if t_start is None:
                        t_start = t
                    # last tick is shortened, so the move stops on time (back == out)
                    time.sleep(min(DT, max(dur - (time.perf_counter() - t_start), 0.0)))
                ser.package = [0] * 6               # stop: all off, speed 0
                t_stop = time.perf_counter()
                ser.send_command(0x12)
                return sps * (t_stop - t_start) / FACTOR

            c0, session, status, _ = frame()
            if status:
                try:
                    dg = ser.read_diag()
                except Exception:
                    dg = None
                raise RuntimeError(self._enc_bad_text(status, dg))
            c0 = np.array(c0)
            sign, mmpr, lines, problems, enc_index = [], [], [], [], []
            for j in range(6):
                before = np.array(frame()[0])
                mm_out = move(j, 1, CAL_MOVE_MM)
                out = np.array(frame()[0])
                mm_back = move(j, 0, mm_out)
                back = np.array(frame()[0])
                d = out - before
                k = int(np.argmax(np.abs(d)))          # the encoder this leg turns
                if abs(d[k]) < 50:
                    problems.append(f'Leg{j + 1}: no encoder moved (magnet, bracket, or the '
                                    'leg did not move?)')
                    sign.append(1); mmpr.append(STEPS_PER_REV / FACTOR); enc_index.append(j)
                    continue
                if k in enc_index:
                    problems.append(f'Leg{j + 1} and Leg{enc_index.index(k) + 1} both turned '
                                    f'encoder {k + 1}')
                enc_index.append(k)
                others = np.delete(np.abs(d), k)
                if others.max() > 50:
                    problems.append(f'Leg{j + 1}: another encoder moved too (by up to '
                                    f'{others.max()} counts)')
                sign.append(1 if d[k] > 0 else -1)
                mmpr.append(mm_out * 4096 / abs(d[k]))
                # leftover after coming back, beyond what the timing explains
                ret = abs(abs(back[k] - before[k]) * mmpr[-1] / 4096 - abs(mm_out - mm_back))
                lines.append(f'Leg{j + 1}: encoder {k + 1}, {"+" if d[k] > 0 else "-"} direction, '
                             f'{mmpr[-1]:.3f} mm per motor turn, came back within {ret:.3f} mm')
            c_end, _, _, _ = frame()
            ser.OFF()
            expect = STEPS_PER_REV / FACTOR
            off = [x for x in mmpr if abs(x / expect - 1) > 0.05]
            if off:
                lines.append(f'\nNOTE: expected {expect:.3f} mm per turn ({STEPS_PER_REV} steps / '
                             f'{FACTOR} steps per mm). If the legs really are this far off, FACTOR '
                             'or the microstepping is wrong -- the encoders are right.')
            spread = (max(mmpr) - min(mmpr)) / np.mean(mmpr)
            if spread > 0.03:
                problems.append(f'mm per turn differs between legs by {spread * 100:.0f}% -- '
                                'check lead screws / microstepping')
            if problems:
                self._cal_result = (False, '\n'.join(problems + [''] + lines))
                return
            c0 = c0[enc_index]                    # leg order from here on
            c_end = np.array(c_end)[enc_index]
            m.cal = {'sign': sign, 'mm_per_rev': [round(x, 5) for x in mmpr],
                     'home_raw': [int(c) % 4096 for c in c0], 'enc_index': enc_index}
            m.save()
            m.reference_at_home(c0, session)
            # the legs are back near home, not exactly: save what they measure
            pose, res = forward_kinematics(self._legs_at, m.legs(c_end), np.zeros(6))
            self._write_pose_file(pose if res < 0.05 else np.zeros(6))
            head = 'Saved to ' + m.cal_path
            if enc_index != list(range(6)):
                head += ('\n\nThe encoders are in a different order from the legs. That is fine '
                         '-- the order is saved with the calibration, nothing to change on the Pico.')
            self._cal_result = (True, head + '\n\n' + '\n'.join(lines))
        except Exception as e:
            self._cal_result = (False, f'Calibration stopped: {e}')
        finally:
            m.raw_mode = False
            if ser is not None:
                for step in (ser.OFF, ser.close_reader, ser.ser.close):
                    try:
                        step()
                    except Exception:
                        pass

    def _pose_file(self):
        if not self._dry:
            return POSE_FILE
        if not os.path.exists(DRY_POSE_FILE):
            # First dry run starts from wherever the real platform is.
            try:
                shutil.copyfile(POSE_FILE, DRY_POSE_FILE)
            except OSError:
                with open(DRY_POSE_FILE, 'w') as f:
                    json.dump([0.0] * 6, f)
        return DRY_POSE_FILE

    def _leg_limits(self):
        """Leg limits live in one place -- the SpaceMouse tab's settings
        (extension per leg + leg speed) -- and the Waves tab checks against them."""
        s = self.sm_panel.settings
        home = np.asarray(self._legs_at([0.0] * 6), float)
        return {'L_min': home + np.array([lg['ext_min'] for lg in s['legs']], float),
                'L_max': home + np.array([lg['ext_max'] for lg in s['legs']], float),
                'leg_v_max': float(s['leg_v_max'])}

    def _legs_at(self, pose):
        """IK: pose [X1,X2,X3,R1,R2,R3] -> 6 leg lengths. Same rotation
        convention as the trajectory control loop."""
        Rabs = (self.R1.solve(pose[3]) @ self.R2.solve(pose[4])
                @ self.R3.solve(pose[5]))
        return self.Platform.position(list(pose[:3]), Rabs)


    # ------------------------------------------------------------------
    def add_trajectory(self):
        spec = self._add_trajectory_from_data()
        self.notebook.select(self.trajectory_tabs[spec['id']])

    def _add_trajectory_from_data(self, name=None, offset=0.0, d=None):
        """Shared by the '+ Add Trajectory' button and timeline loading --
        builds one spec + its TrajectoryTab + its Timeline block."""
        spec = new_trajectory_spec(self._next_id, name=name, offset=offset)
        if d is not None:
            spec['d'] = d
        self._next_id += 1
        mat = build_multiaxis(spec)

        self.timeline.append(spec)
        self.built[spec['id']] = mat
        self.timeline_tab.add_trajectory(spec, mat)

        tab = TrajectoryTab(self.notebook, spec, on_change=self._on_slider_change,
                             on_remove=self.remove_trajectory)
        self.trajectory_tabs[spec['id']] = tab
        self.notebook.add(tab, text=spec['name'])
        return spec

    def remove_trajectory(self, spec):
        if not messagebox.askyesno(
                'Remove trajectory', f"Remove '{spec['name']}'? This can't be undone."):
            return
        spec_id = spec['id']
        tab = self.trajectory_tabs.pop(spec_id, None)
        if tab is not None:
            self.notebook.forget(tab)
            tab.destroy()
        self.timeline = [s for s in self.timeline if s['id'] != spec_id]
        self.built.pop(spec_id, None)
        self.timeline_tab.remove_trajectory(spec_id)

    def clear_timeline(self):
        for spec_id in list(self.trajectory_tabs.keys()):
            tab = self.trajectory_tabs.pop(spec_id)
            self.notebook.forget(tab)
            tab.destroy()
        self.timeline.clear()
        self.built.clear()
        self.timeline_tab.clear()
        self._next_id = 0

    # -- Save / Load -----------------------------------------------------
    def save_timeline_to_path(self, path):
        data = {
            'group_limits': {
                'X': model.get_group_limits('X'),
                'R': model.get_group_limits('R'),
            },
            'trajectories': [
                {'name': s['name'], 'offset': s['offset'], 'd': list(s['d'])}
                for s in self.timeline
            ],
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load_timeline_from_path(self, path):
        with open(path) as f:
            data = json.load(f)

        # Backward compatible with the older format (a bare list of
        # trajectories, no saved group limits) -- current limits are kept.
        if isinstance(data, list):
            trajectories = data
            group_limits = None
        else:
            trajectories = data.get('trajectories', [])
            group_limits = data.get('group_limits')

        self.clear_timeline()

        if group_limits:
            for group in ('X', 'R'):
                gl = group_limits.get(group)
                if gl and all(k in gl for k in ('v_max', 'a_max', 'j_max')):
                    model.set_group_limits(group, gl['v_max'], gl['a_max'], gl['j_max'])
            self._propagate_group_limits(rebuild_timeline=False)  # nothing on timeline yet

        for entry in trajectories:
            d = entry.get('d') or [0.0] * model.N_AXES
            if len(d) < model.N_AXES:      # tolerate a file saved against a
                d = d + [0.0] * (model.N_AXES - len(d))  # different axis count
            elif len(d) > model.N_AXES:
                d = d[:model.N_AXES]
            # Loaded exactly as saved, even if it now exceeds the current
            # axis limits -- the slider will visually clamp to its bound,
            # but the value itself isn't silently rewritten until the user
            # touches it.
            self._add_trajectory_from_data(
                name=entry.get('name'),
                offset=float(entry.get('offset', 0.0)),
                d=d,
            )
        self.notebook.select(self.timeline_tab)

    def _confirm_and_load(self, path):
        if not messagebox.askyesno(
                'Load timeline',
                'Loading will replace the current timeline. Any unsaved '
                'changes will be lost. Continue?'):
            return
        try:
            self.load_timeline_from_path(path)
        except (OSError, ValueError) as e:
            messagebox.showerror('Load failed', f"Couldn't load timeline:\n{e}")
            return
        self.live_panel.status.set(f'loaded timeline from {os.path.basename(path)}')

    def _save_as(self):
        path = filedialog.asksaveasfilename(
            title='Save timeline', defaultextension='.json',
            filetypes=[('JSON', '*.json')])
        if not path:
            return
        self.save_timeline_to_path(path)
        self.live_panel.status.set(f'saved timeline to {os.path.basename(path)}')

    def _open(self):
        path = filedialog.askopenfilename(
            title='Open timeline', filetypes=[('JSON', '*.json')])
        if not path:
            return
        self._confirm_and_load(path)

    def _refresh_presets(self):
        names = sorted(
            os.path.splitext(f)[0] for f in os.listdir(PRESETS_DIR) if f.endswith('.json'))
        self.timeline_tab.refresh_presets(names)

    def _save_preset(self):
        name = simpledialog.askstring('Save preset', 'Preset name:', parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()
        path = os.path.join(PRESETS_DIR, name + '.json')
        if os.path.exists(path) and not messagebox.askyesno(
                'Overwrite preset', f"A preset named '{name}' already exists. Overwrite it?"):
            return
        self.save_timeline_to_path(path)
        self._refresh_presets()
        self.live_panel.status.set(f'saved preset "{name}"')

    def _load_preset(self, name):
        self._confirm_and_load(os.path.join(PRESETS_DIR, name + '.json'))

    def _delete_preset(self, name):
        if not messagebox.askyesno(
                'Delete preset', f"Delete preset '{name}'? This can't be undone."):
            return
        try:
            os.remove(os.path.join(PRESETS_DIR, name + '.json'))
        except OSError as e:
            messagebox.showerror('Delete failed', str(e))
        self._refresh_presets()

    def _reset_pose(self):
        path = self._pose_file()
        if not messagebox.askyesno(
                'Reset pose',
                f"Reset {path} to all zeros? This becomes the starting "
                "pose for the next run."):
            return
        with open(path, 'w') as f:
            json.dump([0.0] * 6, f)
        self.live_panel.status.set(f'{path} reset to 0')
        self.sm_panel.status.set(f'{path} reset to 0')

    def _on_slider_change(self, spec):
        mat = build_multiaxis(spec)
        self.built[spec['id']] = mat
        self.timeline_tab.update_trajectory(spec['id'], mat)

    def _on_run_state(self, state):
        # Lock sliders + timeline dragging + axis limits while a run is
        # live -- edits made mid-run wouldn't affect the run anyway (it's
        # built from a frozen snapshot, see _control_loop), so lock them to
        # avoid confusion.
        enabled = (state != 'running')
        for tab in self.trajectory_tabs.values():
            tab.set_enabled(enabled)
        self.timeline_tab.set_locked(not enabled)
        self.settings_tab.set_enabled(enabled)
        if enabled:
            self._enc_post_run()
        self._set_busy('live', not enabled)

    def _on_sm_run_state(self, state):
        if state != 'running':
            self._enc_post_run()
        self._set_busy('spacemouse', state == 'running')
        if state != 'running' and self._home_after_sm:
            self._home_after_sm = False
            self.root.after(200, self._return_to_zero)

    def _on_wave_run_state(self, state):
        if state != 'running':
            self._enc_post_run()
        self._set_busy('waves', state == 'running')

    def _set_busy(self, who, running):
        """All tabs drive the same serial port + pose file: one at a time.
        A running tab manages its own buttons; every other tab's start
        controls (and the port/dry-run bar) are locked until it finishes."""
        if running:
            self._busy.add(who)
        else:
            self._busy.discard(who)
        free = not self._busy
        if 'live' not in self._busy:
            for btn in (self.live_panel.start_btn, self.live_panel.reset_btn,
                        self.live_panel.home_btn):
                btn.config(state=tk.NORMAL if free else tk.DISABLED)
        self.sm_panel.set_start_enabled(free)
        self.wave_panel.set_start_enabled(free)
        self.enc_panel.set_idle(free)
        self._set_conn_enabled(free)

    # -- Return to 0 -------------------------------------------------------
    @staticmethod
    def _home_spec(pose):
        return {'id': -1, 'name': 'Return to 0', 'offset': 0.0,
                'd': [-float(x) for x in pose]}

    def _peak_step_rate(self, pose, mat):
        """Peak |steps/s| over the homing move, from the same finite-difference
        leg speeds the run will send."""
        n = int(mat.total_duration / DT) + 2
        prev = self._legs_at(list(pose))
        peak = 0.0
        for k in range(1, n + 1):
            p, _, _ = mat.sample(min(k * DT, mat.total_duration))
            cur = self._legs_at([pose[i] + p[i] for i in range(6)])
            peak = max(peak, float(np.max(np.abs(cur - prev))) / DT * FACTOR)
            prev = cur
        return peak

    def _return_to_zero(self):
        """'Return to 0' (Live View and SpaceMouse tabs): plan one synced
        S-curve from the current pose to 0 with the Axis Limits settings,
        confirm, and run it on the Live View tab -- same Stop/Pause/plot as a
        timeline run."""
        if self.sm_panel.running:
            # One click while jogging: stop the jog (that saves the pose),
            # then come back here when it has finished.
            self._home_after_sm = True
            self.sm_panel._on_stop()
            self.sm_panel.status.set('stopping jog, then Return to 0...')
            return
        lv = self.live_panel
        if lv._worker is not None and lv._worker.is_alive():
            return
        if not self._enc_pre_run():          # plan from where the legs really are
            return
        path = self._pose_file()
        try:
            with open(path) as f:
                pose = [float(x) for x in json.load(f)]
            if len(pose) != 6:
                raise ValueError('expected 6 values')
        except (OSError, ValueError) as e:
            messagebox.showerror('Return to 0', f"Can't read {path}: {e}")
            return
        if max(abs(x) for x in pose) < 1e-9:
            for panel in (lv, self.sm_panel):
                panel.status.set(f'already at 0 ({path})')
            return
        spec = self._home_spec(pose)
        try:
            mat = build_multiaxis(spec)
        except Exception as e:
            messagebox.showerror('Return to 0', f'Trajectory planner failed: {e!r}')
            return
        peak = self._peak_step_rate(pose, mat)
        if peak > STEP_CAP:
            messagebox.showerror(
                'Return to 0',
                f'This move would need {peak:.0f} steps/s on a leg, above the '
                f'{STEP_CAP} limit of the MOTOR packet. Lower v_max on the '
                'Axis Limits tab and try again.')
            return
        where = ', '.join(
            f'{name} {pose[i]:+.2f}' if i < 3 else f'{name} {pose[i]:+.4f}'
            for i, name in enumerate(('X1', 'X2', 'X3', 'R1', 'R2', 'R3')))
        mode = '  [DRY RUN -- nothing is sent]' if self._dry else ''
        if not messagebox.askyesno(
                'Return to 0',
                f'Move the platform from\n  {where}\n(mm / rad, from {path})\n'
                f'back to 0?{mode}\n\nDuration {mat.total_duration:.2f} s, peak leg '
                f'speed {peak / FACTOR:.1f} mm/s, using the Axis Limits settings.'):
            return
        self.notebook.select(lv)
        lv.run_once(self._home_loop, status='returning to 0...')

    def _on_group_limits_applied(self, parsed):
        for group, (v, a, j) in parsed.items():
            model.set_group_limits(group, v, a, j)
        self._propagate_group_limits()

    def _propagate_group_limits(self, rebuild_timeline=True):
        """Rebuild every trajectory's MultiAxisTrajectory against the current
        X/R group limits (durations may change), and refresh the displayed
        limits on every open trajectory tab."""
        if rebuild_timeline:
            for spec in self.timeline:
                mat = build_multiaxis(spec)
                self.built[spec['id']] = mat
                self.timeline_tab.update_trajectory(spec['id'], mat)
        for tab in self.trajectory_tabs.values():
            tab.refresh_limits()
        self.settings_tab.refresh_from_model()

    # ------------------------------------------------------------------
    # Return-to-0 loop. Unlike the timeline loop it does not assume every
    # tick lasts exactly DT: it keeps an estimate of the ACTUAL leg lengths
    # by integrating the step rates it sent over the real time each was
    # active (exactly what the firmware does, including ignoring rates below
    # 11 steps/s), and each tick commands the speed that takes the legs from
    # that estimate to where the trajectory should be one tick later. Tick
    # jitter and step rounding are therefore corrected as it goes, and the
    # legs land on the true home lengths, not just "0" in the pose file.
    # ------------------------------------------------------------------
    def _home_loop(self, panel):
        pose_file = self._pose_file()
        try:
            with open(pose_file) as f:
                start = [float(x) for x in json.load(f)]
            if len(start) != 6:
                raise ValueError('expected 6 values')
        except (OSError, ValueError) as e:
            panel.error(f"can't read {pose_file} ({e})")
            panel.done()
            return
        if max(abs(x) for x in start) < 1e-9:
            panel.info('already at 0')
            panel.done()
            return
        try:
            mat = build_multiaxis(self._home_spec(start))
        except Exception as e:
            panel.error(f'trajectory planner failed ({e!r})')
            panel.done()
            return
        T = mat.total_duration

        try:
            SER = self._make_serial()
            SER.ON()
        except Exception as e:
            panel.error(f'serial: could not open {self._port or "(none)"} ({e}) -- '
                        'tick "Dry run" to test without hardware')
            panel.done()
            return
        dry = getattr(SER, 'dry', False)
        panel.info('returning to 0' + (' (dry run)...' if dry else '...'))

        def pose_at(t):
            p, _, _ = mat.sample(min(max(t, 0.0), T))
            return [start[i] + float(p[i]) for i in range(6)]

        L_est = np.array(self._legs_at(start), dtype=float)   # estimated actual legs
        rate = np.zeros(6)          # steps/s the firmware is applying right now
        t_sent = [None]             # when `rate` took effect

        def advance(to):
            # credit the rate in force since the last packet, up to `to`
            nonlocal L_est
            if t_sent[0] is not None:
                L_est = L_est + rate / FACTOR * (to - t_sent[0])
            t_sent[0] = to

        def send(speeds):
            advance(time.perf_counter())      # the old rate ran until right now
            SER.pack_on([1 if x else 0 for x in speeds])
            SER.pack_dir([1 if x > 0 else 0 for x in speeds])
            SER.pack_speed([abs(int(x)) for x in speeds])
            SER.MOTOR()
            rate[:] = speeds
        t0 = time.perf_counter()
        next_tick = t0
        t = 0.0
        pause_start = None
        finished = False
        note = None
        try:
            while True:
                if panel.stop_requested():
                    break
                now = time.perf_counter()
                advance(now)

                if panel.paused():
                    if pause_start is None:
                        pause_start = now
                        send([0] * 6)
                    time.sleep(DT)
                    continue
                if pause_start is not None:
                    t0 += now - pause_start      # resume the trajectory where it was
                    pause_start = None

                t = now - t0
                L_target = np.array(self._legs_at(pose_at(t + DT)), dtype=float)
                vel = (L_target - L_est) / DT
                sps = np.clip(np.round(vel * FACTOR), -STEP_CAP, STEP_CAP).astype(int)
                effective = np.where(np.abs(sps) >= 11, sps, 0)   # firmware ignores < 11

                if t >= T and not np.any(effective):
                    finished = True               # trajectory over and legs are there
                    break
                if t > T + 2.0:
                    note = (f'legs still {np.max(np.abs(L_target - L_est)):.3f} mm '
                            'from target 2 s after the move -- stopped')
                    break

                send(effective)
                check = getattr(SER, 'enc_check', None)
                if check:
                    L_est = L_est + check(L_est)   # fault check; closed loop: correction
                panel.push(t, L_est.copy(), vel)

                next_tick += DT
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -DT:
                    next_tick = time.perf_counter()
        except EncoderFault as e:
            panel.error(f'ENCODER FAULT: {e} -- motors stopped')
        except Exception as e:
            panel.error(f'serial error mid-run ({e}) -- motors may still be running! '
                        'saved pose is the last commanded one')
        finally:
            try:
                send([0] * 6)        # also brings L_est up to this exact moment
            except Exception:
                advance(time.perf_counter())
                rate[:] = 0
            for step in (SER.OFF, SER.print, SER.ser.close):
                try:
                    step()
                except Exception:
                    pass
            if finished:
                final = [0.0] * 6
            else:
                # Stopped early: the legs kept moving until the zero packet,
                # so save the point on the trajectory whose legs match the
                # estimate best, not the last tick's nominal time.
                cands = np.linspace(max(0.0, t - DT), min(T, t + 3 * DT), 81)
                errs = [np.max(np.abs(np.array(self._legs_at(pose_at(c))) - L_est))
                        for c in cands]
                final = pose_at(float(cands[int(np.argmin(errs))]))
            try:
                with open(pose_file, 'w') as f:
                    json.dump(final, f)
            except OSError as e:
                panel.error(f'could not save {pose_file}: {e}')
            if note:
                panel.error(note)
            extra = SER.summary() if dry else None
            panel.done(('at 0' + (', ' + extra if extra else '')) if finished else extra)

    # ------------------------------------------------------------------
    # Live View control loop, generalized to N free-positioned,
    # possibly-overlapping trajectories. Supports Pause (freeze in place)
    # and Loop, with a variable overlap: the next loop pass can start
    # ramping up before the current pass has fully finished decelerating,
    # summed together (same blending idea as the original script's
    # hardcoded 0.4s handoff between its two moves), instead of a hard
    # stop-then-restart at zero velocity every cycle.
    # ------------------------------------------------------------------
    def _control_loop(self, panel):
        # Everything that can fail (pose file, serial port) is checked
        # before anything moves. Once the port is open, every exit -- normal
        # end, Stop, or the port dying mid-run -- goes through the same
        # finally: OFF (best effort), close, save pose, panel.done().
        pose_file = self._pose_file()
        try:
            with open(pose_file) as f:
                start = json.load(f)
            if len(start) != 6:
                raise ValueError('expected 6 values')
        except (OSError, ValueError) as e:
            panel.error(f"can't read {pose_file} ({e}) -- use Reset Pose to 0 first")
            panel.done()
            return

        # Freeze a snapshot of the timeline for this run -- sliders are
        # pre-run-only, so further edits during the run must not affect it.
        specs = [dict(s, d=list(s['d'])) for s in self.timeline]
        try:
            built = [build_multiaxis(s) for s in specs]
        except Exception as e:
            panel.error(f'trajectory planner failed ({e!r}) -- check the move sizes')
            panel.done()
            return
        time_stop = timeline_span(specs, built)

        final_X, final_ang = start[:3], start[3:6]

        if not specs or time_stop <= 0:
            panel.done()
            return

        try:
            SER = self._make_serial()
            SER.ON()
        except Exception as e:
            panel.error(f'serial: could not open {self._port or "(none)"} ({e}) -- '
                        'tick "Dry run" to test without hardware')
            panel.done()
            return
        if getattr(SER, 'dry', False):
            panel.info('running (dry run -- nothing sent to hardware)...')

        loop_enabled = panel.loop_enabled()
        loop_count = panel.loop_count()          # None = infinite, else a positive int
        overlap = min(panel.loop_overlap(), time_stop * 0.95)  # keep period > 0
        period = time_stop - overlap

        # base_start = pose baseline once every fully-retired pass is folded in.
        base_start = list(start)
        # "current" pass: t_curr is its start time on the global_timer clock.
        t_curr = 0.0
        t_next = None       # start time of the overlapping next pass, once armed
        loops_done = 0       # number of passes fully retired so far

        global_timer = 0.0   # monotonic -- drives both sampling and the plot's x-axis
        was_paused = False

        # Leg tracking, as in Return to 0 and Waves: L_est is where the legs
        # actually are, from the speeds sent and how long each one ran. Each
        # tick asks for the speed that gets from L_est to the plan's next
        # point, so a late tick doesn't turn into overshoot. (The plan itself
        # runs on its own DT clock; if ticks are slow it just runs slower.)
        L_est = np.array(self._legs_at(start), dtype=float)
        rate = np.zeros(6)
        t_sent = [None]

        def advance(to):
            nonlocal L_est
            if t_sent[0] is not None:
                L_est = L_est + rate / FACTOR * (to - t_sent[0])
            t_sent[0] = to

        def send(speeds):
            advance(time.perf_counter())
            SER.pack_on([1 if x else 0 for x in speeds])
            SER.pack_dir([1 if x > 0 else 0 for x in speeds])
            SER.pack_speed([abs(int(x)) for x in speeds])
            SER.MOTOR()
            rate[:] = speeds

        def speeds_to(L_target):
            sps = np.clip(np.round((L_target - L_est) / DT * FACTOR), -STEP_CAP, STEP_CAP).astype(int)
            return np.where(np.abs(sps) >= 11, sps, 0)       # firmware ignores < 11

        check = getattr(SER, 'enc_check', None)
        landed = False

        try:
            while True:
                if panel.stop_requested():
                    break

                if panel.paused():
                    if not was_paused:
                        send([0] * 6)
                        was_paused = True
                    time.sleep(DT)
                    continue
                was_paused = False

                now = time.perf_counter()
                advance(now)
                global_timer += DT

                local_curr = global_timer - t_curr

                # Arm the next pass `overlap` seconds before the current one
                # would finish, but only if another loop pass is allowed.
                next_pass_number = loops_done + 2
                can_spawn_more = loop_enabled and (
                    loop_count is None or next_pass_number <= loop_count)
                if t_next is None and can_spawn_more and local_curr >= period:
                    t_next = t_curr + period

                p_curr, v_curr, _ = sample_timeline(specs, built, local_curr)
                if t_next is not None:
                    local_next = global_timer - t_next
                    p_next, v_next, _ = sample_timeline(specs, built, local_next)
                else:
                    p_next, v_next = [0.0] * model.N_AXES, [0.0] * model.N_AXES

                p = [p_curr[i] + p_next[i] for i in range(model.N_AXES)]
                v = [v_curr[i] + v_next[i] for i in range(model.N_AXES)]

                cur_X = [base_start[i] + p[i] for i in range(3)]
                cur_ang = [base_start[3 + i] + p[3 + i] for i in range(3)]

                Rabs = (self.R1.solve(cur_ang[0]) @ self.R2.solve(cur_ang[1])
                        @ self.R3.solve(cur_ang[2]))
                leg = self.Platform.position(cur_X, Rabs)
                vel = self.Platform.velocity(v)

                # Send every tick, zeros included: the firmware's command
                # timeout stops the motors if packets stop, and with encoders
                # on each packet also fetches the legs' measured positions.
                send(speeds_to(np.asarray(leg, float)))
                if check:
                    L_est = L_est + check(L_est)   # fault check; closed loop: correction

                panel.push(global_timer, leg, vel)
                final_X, final_ang = cur_X, cur_ang

                # Once the current pass has fully landed, either fold it
                # into base_start and promote the already-running next pass
                # to "current" (loop continues, seamlessly), or -- if no
                # next pass was armed -- this was genuinely the last pass.
                if local_curr >= time_stop:
                    loops_done += 1
                    if t_next is not None:
                        base_start = [base_start[i] + p_curr[i] for i in range(model.N_AXES)]
                        t_curr = t_next
                        t_next = None
                    else:
                        landed = True
                        break

                elapsed = time.perf_counter() - now
                if elapsed < DT:
                    time.sleep(DT - elapsed)

            # Plan finished: keep ticking until the legs are on the last point.
            if landed:
                L_end = np.asarray(leg, float)
                t_give_up = time.perf_counter() + 1.0
                while time.perf_counter() < t_give_up and not panel.stop_requested():
                    time.sleep(DT)
                    advance(time.perf_counter())
                    sps = speeds_to(L_end)
                    send(sps)
                    if check:
                        L_est = L_est + check(L_est)
                    if not np.any(sps):
                        break
        except EncoderFault as e:
            panel.error(f'ENCODER FAULT: {e} -- motors stopped')
        except Exception as e:
            panel.error(f'serial error mid-run ({e}) -- motors may still be running! '
                        'saved pose is the last commanded one')
        finally:
            try:
                send([0] * 6)
            except Exception:
                pass
            for step in (SER.OFF, SER.print, SER.ser.close):
                try:
                    step()
                except Exception:
                    pass
            try:
                values_out = np.concatenate([final_X, final_ang])
                with open(pose_file, 'w') as f:
                    json.dump(values_out.tolist(), f)
            except OSError as e:
                panel.error(f'could not save {pose_file}: {e}')
            panel.done(SER.summary() if getattr(SER, 'dry', False) else None)


if __name__ == '__main__':
    root = tk.Tk()
    root.configure(bg=theme.BG)
    app = TrajectoryApp(root)
    root.mainloop()
