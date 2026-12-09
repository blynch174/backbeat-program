"""Shared plotting style, so every figure reads as one set.

Each drum keeps the same hue in every figure, and the hues are checked
for colour-vision separation. Spectrograms use a single-hue ramp rather
than a rainbow, since magnitude is one quantity.

Two themes, chosen with the BACKBEAT_THEME environment variable:

    python scripts/make_figures.py                      # light, for the report
    BACKBEAT_THEME=dark python scripts/make_figures.py  # dark, for the slides
"""

from __future__ import annotations

import os

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

DARK = os.environ.get("BACKBEAT_THEME", "light").lower() == "dark"

# The dark surface is the slide's own background, so an opaque save already
# matches it. Transparency is only for sitting a figure on a panel instead.
TRANSPARENT = os.environ.get("BACKBEAT_TRANSPARENT", "").lower() in {"1", "true", "yes"}

INSTRUMENT_COLORS = (
    {"kick": "#3B9EFF", "snare": "#FF8A3D", "hihat": "#2DD4A7"}
    if DARK
    else {"kick": "#257de0", "snare": "#f47230", "hihat": "#00b894"}
)

INSTRUMENT_LABELS = {
    "kick": "Kick",
    "snare": "Snare",
    "hihat": "Hi-hat",
}

# Text and furniture. Never a series colour.
TEXT_PRIMARY = "#E8ECF2" if DARK else "#191919"
TEXT_SECONDARY = "#8B97A8" if DARK else "#666666"
GRID = "#273243" if DARK else "#e4e4e4"
SURFACE = "#0E1116" if DARK else "#ffffff"
PANEL = "#161B22" if DARK else "#f5f9ff"

# Spectrogram magnitude: one hue, quiet to loud. The dark ramp starts at the
# slide's panel colour so an empty cell recedes instead of glowing.
SEQUENTIAL_STEPS = (
    [
        "#161B22", "#17233a", "#192c4f", "#1b3666", "#1d417e",
        "#204c96", "#2358ae", "#2765c6", "#2c72dc", "#3280ec",
        "#3B9EFF", "#5aafff", "#7cc0ff", "#a2d2ff", "#c9e5ff",
    ]
    if DARK
    else [
        "#f5f9ff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3",
        "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e", "#092a57",
    ]
)

SPECTROGRAM_CMAP = LinearSegmentedColormap.from_list("backbeat_blue", SEQUENTIAL_STEPS)

# For charts with one series, where a categorical hue would imply meaning.
NEUTRAL = INSTRUMENT_COLORS["kick"]


def apply_style():
    """Set the matplotlib defaults used across the report."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.transparent": TRANSPARENT,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "font.family": "sans-serif",
            "text.color": TEXT_PRIMARY,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlepad": 10,
            "axes.grid": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
        }
    )


def recede_axes(ax, keep=("left", "bottom")):
    """Drop the frame to the two axes that carry meaning."""
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)
    ax.tick_params(length=3, width=0.8)


def horizontal_grid(ax):
    """Add a recessive horizontal grid, drawn behind the marks."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)


def text_on(rgba):
    """Readable text colour for a filled cell, by the fill's own luminance.

    A fixed threshold breaks on a theme change, since the light ramp runs
    pale to dark and the dark ramp runs dark to pale.
    """
    channels = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in rgba[:3]
    ]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return "#0E1116" if luminance > 0.33 else "#FFFFFF"
