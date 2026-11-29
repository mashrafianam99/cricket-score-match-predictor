"""Matplotlib/seaborn look matching the app's "Scoreboard" theme. Applied on import (by eda.py and evaluate.py).

Colormaps registered here: "scoreboard" (cream -> pitch green) and "scoreboard_div" (leather red <-> cream <-> green).
"""
import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

PITCH, PITCH_DARK, LEATHER = "#1E6B47", "#0F2E22", "#B4232A"
CREAM, INK, MUTED, LINE = "#F6F4EE", "#1C2B25", "#5B6B63", "#DCD6C8"
# Series order: green, red, gold, slate blue, pale green, brown, grey — distinct in hue and in lightness.
SERIES = [PITCH, LEATHER, "#C8962E", "#3F6E8C", "#7FB89A", "#7A4E2D", "#8C8A80"]

for name, colors in {"scoreboard": [CREAM, "#9CCBB0", PITCH, PITCH_DARK],
                     "scoreboard_div": [LEATHER, "#E9B8B5", CREAM, "#9CCBB0", PITCH]}.items():
    if name not in mpl.colormaps:
        mpl.colormaps.register(LinearSegmentedColormap.from_list(name, colors))

mpl.rcParams.update({
    "figure.facecolor": CREAM, "savefig.facecolor": CREAM,
    "axes.facecolor": "#FFFFFF", "axes.edgecolor": LINE, "axes.linewidth": 1,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ECE8DD", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=SERIES),
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "legend.frameon": False, "image.cmap": "scoreboard",
    "lines.linewidth": 2, "lines.markersize": 5, "patch.edgecolor": "none",
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
})
