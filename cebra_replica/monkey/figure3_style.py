"""Shared Figure 3 color mappings for CEBRA and Soft renderers."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap


# Match the official Figure 3 source: direction values 0..7 map to hsv(i / 8).
DIRECTION_COLORS = tuple(plt.cm.hsv(index / 8) for index in range(8))


def add_direction_colorbar(figure, *, width=4.2, bottom=0.40, height=0.16):
    """Place the eight direction colors in a reserved strip below the panels."""
    figure_width, figure_height = figure.get_size_inches()
    slots = range(len(DIRECTION_COLORS))
    degrees = [f"{45 * index}°" for index in slots]
    cmap = ListedColormap(DIRECTION_COLORS)
    norm = BoundaryNorm([index - 0.5 for index in range(cmap.N + 1)], cmap.N)
    axis = figure.add_axes([(figure_width - width) / (2 * figure_width),
                            bottom / figure_height, width / figure_width, height / figure_height])
    colorbar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axis,
                               orientation="horizontal", ticks=list(slots))
    colorbar.set_ticklabels(degrees)
    colorbar.set_label("Movement direction (°)", fontsize=10, labelpad=3)
    colorbar.minorticks_off()
    colorbar.ax.tick_params(length=0, pad=2, labelsize=10)
    colorbar.outline.set_linewidth(.6)

# Match the official continuous position colors and common physical scale.
POSITION_CMAP = "seismic"
POSITION_LIMITS = (-15.0, 15.0)


SOFT_OBJECTIVE_LABELS = {
    "time_only": "Time",
    "behavior_only": "Position X,Y",
    "joint": "Time + Position X,Y",
}
