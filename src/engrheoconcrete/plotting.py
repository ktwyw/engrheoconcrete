"""Publication-grade Matplotlib styling helpers (lazy-loaded by engrheoconcrete)."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from ._validation import as_real_float

PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "slate": "#4A5568",
    "gray": "#718096",
}


def set_plot_style() -> None:
    """Apply clean textbook Matplotlib defaults."""
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E0",
            "legend.fontsize": 8.4,
            "lines.linewidth": 1.9,
            "lines.markersize": 5.2,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.06) -> None:
    """Place a bold panel identifier such as '(a)' in axes coordinates."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def slope_triangle(
    ax: plt.Axes,
    x0: float,
    y0: float,
    order: float,
    decade_span: float = 0.35,
    color: str = "#4A5568",
) -> None:
    """Draw a log-log convergence slope reference triangle of exponent ``order``."""
    x0 = as_real_float(x0, "x0", positive=True)
    y0 = as_real_float(y0, "y0", positive=True)
    order = as_real_float(order, "order")
    decade_span = as_real_float(decade_span, "decade_span", positive=True)
    x1 = x0 * (10.0**decade_span)
    y1 = y0 * ((x1 / x0) ** order)
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=color, lw=1.1, ls="-")
    if order >= 0.0:
        y_lbl, va_lbl = y0 * 0.86, "top"
    else:
        y_lbl, va_lbl = y0 / 0.86, "bottom"
    ax.text(
        np.sqrt(x0 * x1),
        y_lbl,
        f"slope {order:g}",
        color=color,
        fontsize=8.2,
        ha="center",
        va=va_lbl,
    )
