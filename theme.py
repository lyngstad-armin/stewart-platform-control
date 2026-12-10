"""
theme.py
Centralized visual style: the sv-ttk light theme plus a small color palette
shared across the Timeline canvas, trajectory tabs, and the Live View plot,
so a given trajectory reads as "the same color" everywhere it appears.

Requires:  pip install sv-ttk
Falls back to Tkinter's built-in 'clam' theme (less polished, but the app
still runs) if sv_ttk isn't installed.
"""

from tkinter import ttk

try:
    import sv_ttk
    _HAS_SV_TTK = True
except ImportError:
    _HAS_SV_TTK = False

# -- palette ---------------------------------------------------------------
BG = '#fafafa'
CANVAS_BG = '#f3f4f6'
TEXT_MUTED = '#6b7280'
BORDER = '#1e293b'
ACCENT = '#2563eb'
DANGER = '#dc2626'
RULER_LINE = '#e5e7eb'
RULER_TEXT = '#9ca3af'
PLOT_GRID = '#e5e7eb'
PLOT_SPINE = '#d1d5db'

# Distinct, readable colors, one per trajectory -- cycled by the
# trajectory's own id, so the same trajectory keeps the same color on both
# its Timeline block and its own tab without needing to store it separately.
BLOCK_PALETTE = [
    '#93c5fd',  # blue
    '#6ee7b7',  # green
    '#fcd34d',  # amber
    '#f9a8d4',  # pink
    '#c4b5fd',  # violet
    '#fdba74',  # orange
    '#86efac',  # lime
    '#fca5a5',  # red
]


def block_color(index):
    return BLOCK_PALETTE[index % len(BLOCK_PALETTE)]


def apply_theme(root):
    """Apply the shared theme to the whole app. Call once, right after
    creating the root Tk() window, before building any widgets."""
    style = ttk.Style(root)
    if _HAS_SV_TTK:
        sv_ttk.set_theme('light')   # also registers its own 'Accent.TButton'
    else:
        style.theme_use('clam')
        # Hand-rolled stand-in for sv_ttk's Accent.TButton, since 'clam'
        # doesn't provide one.
        style.configure('Accent.TButton', foreground='white', background=ACCENT)
        style.map('Accent.TButton', background=[('active', '#1d4ed8')])

    # Text-color-only style for destructive actions -- safe across themes,
    # since background recoloring is unreliable on image-based ttk themes
    # (including sv_ttk) but foreground color is universally respected.
    style.configure('Danger.TButton', foreground=DANGER)
