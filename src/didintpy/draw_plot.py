###########################################################################################
# draw_plot.py: drawing a DiDIntPlot with Matplotlib                                      #
#                                                                                         #
#   Section 1: Colours and theme                                                          #
#   Section 2: Drawing a layout: panels, lines, reference lines and legend                #
#   Section 3: Axis ticks                                                                 #
#                                                                                         #
# This module is only imported when a plot is drawn. What a plot shows is decided in      #
# plots.py (plot_layout); here it is only drawn. Lengths are in inches and font sizes in  #
# points, as in Matplotlib.                                                               #
###########################################################################################

import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ._messages import DiDIntError
from .data_checks import is_number

###########################################################################################
# Section 1: Colours and theme                                                            #
###########################################################################################

# Colours of the lines that are told apart by colour (treated regions, estimates), in a fixed
# order; of the event study estimates and their confidence band; of the control regions' lines
# and of their average; of the vertical line at the first treated period; and of text, axes
# and grid
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                 "#8c5a2b", "#12a5c9", "#9a9c00", "#a23b8f", "#0d366b", "#7ac74f", "#7b1f1f", "#00695c"]
SERIES_LINESTYLES = ["-", "--", "-."]
ESTIMATE_COLOR = "#1f1f1d"
ESTIMATE_BAND = {"color": "#2a78d6", "alpha": 0.2}
CONTROL_COLOR = "#b9b8b0"
CONTROL_MEAN_COLOR = "#52514e"
TREATMENT_LINE = {"color": "#1f1f1d", "linestyle": "--", "linewidth": 1.2}
TEXT_COLOR = "#0b0b0b"
SECONDARY_TEXT_COLOR = "#52514e"
AXIS_COLOR = "#898781"
GRID_COLOR = "#e6e5df"
STRIP_COLOR = "#ecebe6"


def series_color(index):

    # The colour of the coloured line number `index` (from 1)
    return SERIES_COLORS[(index - 1) % len(SERIES_COLORS)]


def series_linestyle(index):

    # Its line style: when there are more lines than colours, the colours are used again with
    # another style
    return SERIES_LINESTYLES[(index - 1) // len(SERIES_COLORS) % len(SERIES_LINESTYLES)]


def didint_theme():

    # The default look, as Matplotlib settings: white panels with a light grid and a frame
    return {"figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
            "font.size": 9.5, "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
            "axes.edgecolor": AXIS_COLOR, "axes.linewidth": 0.8, "axes.axisbelow": True,
            "axes.spines.top": True, "axes.spines.right": True,
            "axes.grid": True, "axes.grid.axis": "both", "grid.color": GRID_COLOR, "grid.linewidth": 0.8, "grid.linestyle": "-",
            "xtick.color": AXIS_COLOR, "ytick.color": AXIS_COLOR, "xtick.major.size": 3, "ytick.major.size": 3,
            "xtick.labelcolor": SECONDARY_TEXT_COLOR, "ytick.labelcolor": SECONDARY_TEXT_COLOR,
            "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.title_fontsize": 8.5,
            "lines.solid_capstyle": "round"}


###########################################################################################
# Section 2: Drawing a layout: panels, lines, reference lines and legend                  #
###########################################################################################

# Lines with at most this many points are drawn with markers
MAX_POINTS_WITH_MARKERS = 30

# Size of the title, and the width of a character of it relative to that size (an estimate
# for the bold font, used to make the title fit the figure)
TITLE_FONTSIZE = 11.5
TITLE_CHARACTER_WIDTH = 0.62

# A legend with more entries than this is not drawn, and the number of entries on a row of it
MAX_LEGEND_ENTRIES = 40
LEGEND_ENTRIES_PER_ROW = 7

# Estimated width (in inches) of an entry of the legend: its mark and gaps, and each character
# of its label
LEGEND_MARK_WIDTH = 0.5
LEGEND_CHARACTER_WIDTH = 0.071

# Heights and gaps (in inches): the strip above a panel, the gaps between panels, a line of
# the title, of the line under it, of the axis labels, of the tick labels and of the legend
STRIP_HEIGHT = 0.24
PANEL_GAP = 0.12
TITLE_HEIGHT = 0.30
SUBTITLE_HEIGHT = 0.20
LABEL_HEIGHT = 0.24
TICK_LABEL_HEIGHT = 0.20
LEGEND_ROW_HEIGHT = 0.19
MARGIN = 0.12


def draw_layout(layout, ncols=None, size=None, theme=None):

    # The figure: a title (with a second line under it), a grid of panels that share their axes
    # (one panel per element of `layout.panels`, filled row by row), the axis labels and a
    # legend below the panels
    with matplotlib.rc_context(didint_theme() if theme is None else theme):
        return draw_figure(layout, ncols, size)


def draw_figure(layout, ncols, size):
    n_panels = len(layout.panels)
    ncols = ncols or layout.ncols or (n_panels if n_panels <= 3 else math.ceil(math.sqrt(n_panels)))
    ncols = min(ncols, n_panels)
    nrows = math.ceil(n_panels / ncols)
    with_markers = draws_markers(layout)
    handles, labels = legend_contents(layout, with_markers)
    has_legend = 2 <= len(labels) <= MAX_LEGEND_ENTRIES

    # By default the figure is wide enough for its panels and for its title; in a figure of a
    # given size, a title that is too long is drawn smaller.
    # The legend has as many rows as its entries need to fit the width of the figure.
    title_width = TITLE_CHARACTER_WIDTH * TITLE_FONTSIZE / 72 * len(layout.title)
    if size is None:
        width = max(5.6, 3.0 * ncols + 0.8, title_width + 0.6)
    else:
        size = check_size(size)
        width = size[0]
    legend_rows = legend_rows_for(labels, layout.legend_title, width - 0.7) if has_legend else 0
    legend_height = 0.12 + LEGEND_ROW_HEIGHT * legend_rows if has_legend else 0.0
    header_height = TITLE_HEIGHT * bool(layout.title) + SUBTITLE_HEIGHT * bool(layout.subtitle)
    height = 2.5 * nrows + 0.7 + header_height + legend_height if size is None else size[1]
    title_fontsize = TITLE_FONTSIZE if title_width <= width - 0.6 else max(6.5, TITLE_FONTSIZE * (width - 0.6) / title_width)

    figure = plt.figure(figsize=(width, height))
    axes = []
    xticks, xlabels = axis_ticks(layout, (width - 0.8) / ncols)
    for panel in range(n_panels):
        shared = axes[0] if axes else None
        axis = figure.add_axes((0.1, 0.1, 0.8, 0.8), sharex=shared, sharey=shared, label=f"panel {panel}")
        axes.append(axis)
        draw_panel(axis, layout, panel, with_markers)

        # Tick labels on the outside of the grid only: at the left of the first column, and
        # under the panels that have no panel below them
        axis.tick_params(labelleft=panel % ncols == 0, labelbottom=panel + ncols >= n_panels)
    if xticks is not None:
        axes[0].set_xticks(xticks, labels=xlabels)

    # Places the panels in the figure: the space at the left depends on the width of the tick labels
    renderer = figure.canvas.get_renderer() if hasattr(figure.canvas, "get_renderer") else figure._get_renderer()
    axes[0].set_position((0, 0, 1 / ncols, 1 / nrows))
    tick_labels = max((label.get_window_extent(renderer).width for label in axes[0].get_yticklabels()), default=0) / figure.dpi
    left = MARGIN + LABEL_HEIGHT + tick_labels + 0.08
    top = height - MARGIN - header_height
    bottom = MARGIN + legend_height + LABEL_HEIGHT + TICK_LABEL_HEIGHT
    panel_width = (width - MARGIN - left - PANEL_GAP * (ncols - 1)) / ncols
    panel_height = (top - bottom - PANEL_GAP * (nrows - 1)) / nrows - STRIP_HEIGHT
    if panel_width <= 0 or panel_height <= 0:
        plt.close(figure)
        raise DiDIntError(f"The plot does not fit in a figure of {width:g} by {height:g} inches: give a larger 'size'.")
    for panel, (axis, panel_title) in enumerate(zip(axes, layout.panels)):
        row, column = divmod(panel, ncols)
        x0 = left + column * (panel_width + PANEL_GAP)
        y0 = top - (row + 1) * (panel_height + STRIP_HEIGHT) - row * PANEL_GAP
        axis.set_position((x0 / width, y0 / height, panel_width / width, panel_height / height))

        # The title of the panel, in a shaded strip above it
        axis.add_patch(Rectangle((0, 1), 1, STRIP_HEIGHT / panel_height, transform=axis.transAxes, clip_on=False,
                                 facecolor=STRIP_COLOR, edgecolor=matplotlib.rcParams["axes.edgecolor"],
                                 linewidth=matplotlib.rcParams["axes.linewidth"], zorder=2))
        axis.text(0.5, 1 + STRIP_HEIGHT / panel_height / 2, panel_title, transform=axis.transAxes, ha="center", va="center_baseline",
                  fontweight="bold", fontsize=strip_fontsize(panel_title, panel_width), zorder=3)

    # The title and the line under it, centred above the panels, and the axis labels
    centre = (left + (width - MARGIN - left) / 2) / width
    if layout.title:
        figure.text(centre, (height - MARGIN) / height, layout.title, ha="center", va="top", fontweight="bold", fontsize=title_fontsize)
    if layout.subtitle:
        figure.text(centre, (top + SUBTITLE_HEIGHT) / height, layout.subtitle, ha="center", va="top", color=SECONDARY_TEXT_COLOR)
    figure.text(centre, (bottom - TICK_LABEL_HEIGHT - LABEL_HEIGHT / 2) / height, layout.xlabel, ha="center", va="center")
    figure.text((MARGIN + LABEL_HEIGHT / 2) / width, (bottom + top) / 2 / height, layout.ylabel, ha="center", va="center", rotation=90)

    if has_legend:
        draw_legend(figure, renderer, layout, handles, labels, legend_rows, centre)
    return figure


def check_size(size):

    # The size of the figure as a pair of positive numbers
    try:
        size = tuple(size)
    except TypeError:
        size = ()
    if len(size) != 2 or not all(is_number(value) and value > 0 for value in size):
        raise DiDIntError("'size' must be a pair of positive numbers (width, height), in inches.")
    return size


def strip_fontsize(title, panel_width):

    # Font size of the title of a panel: smaller when it would not fit the width of the panel
    needed = TITLE_CHARACTER_WIDTH * 8.5 / 72 * len(title)
    return 8.5 if needed <= panel_width - 0.1 else max(5, 8.5 * (panel_width - 0.1) / needed)


def draw_legend(figure, renderer, layout, handles, labels, legend_rows, centre):

    # The legend below the panels, with its title at the left of its entries
    width, height = figure.get_size_inches()
    legend = figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(centre, MARGIN / 2 / height), frameon=False,
                           ncols=math.ceil(len(labels) / legend_rows), borderpad=0.2, borderaxespad=0, handlelength=2.0,
                           columnspacing=1.5, labelspacing=0.45, handletextpad=0.6)
    if not layout.legend_title:
        return
    entries = legend.get_window_extent(renderer)
    title = figure.text(0, 0, layout.legend_title, ha="right", va="center", fontweight="bold", fontsize=8.5)
    title_width = title.get_window_extent(renderer).width + 0.16 * figure.dpi
    figure_width = width * figure.dpi
    legend.set_bbox_to_anchor((centre + title_width / 2 / figure_width, MARGIN / 2 / height), figure.transFigure)
    title.set_position(((entries.x0 + title_width / 2 - 0.08 * figure.dpi) / figure_width,
                        (entries.y0 + entries.y1) / 2 / (height * figure.dpi)))


def legend_rows_for(labels, title, width):

    # The number of rows of the legend: the smallest number, with at most
    # LEGEND_ENTRIES_PER_ROW entries on a row, for which the legend is estimated to fit in
    # `width`. The entries fill the legend column by column.
    for rows in range(math.ceil(len(labels) / LEGEND_ENTRIES_PER_ROW), len(labels) + 1):
        columns = [labels[start:start + rows] for start in range(0, len(labels), rows)]
        entries = sum(LEGEND_MARK_WIDTH + LEGEND_CHARACTER_WIDTH * max(map(len, column)) for column in columns)
        if entries + LEGEND_CHARACTER_WIDTH * len(title) <= width:
            return rows
    return max(len(labels), 1)


def draws_markers(layout):

    # Markers are drawn on the lines of estimates, and on those of a treated region and of the
    # average control region when a panel compares the two, unless the lines have many points
    series = layout.series[layout.series["role"].isin(["estimate", "treated", "control_mean"])]
    if len(series) == 0:
        return False
    points = series.groupby(["panel", "group"]).size()
    lines_in_panel = points.groupby("panel").size()
    return bool(lines_in_panel.max() <= 2 and points.max() <= MAX_POINTS_WITH_MARKERS)


def draw_panel(axis, layout, panel, with_markers):

    # The lines of one panel, from back to front: the reference lines, the control regions,
    # their average, then the treated regions or the estimates
    for x in layout.vlines.loc[layout.vlines["panel"] == panel, "x"]:
        axis.axvline(x, zorder=1.5, **TREATMENT_LINE)
    series = layout.series[layout.series["panel"] == panel]
    for zorder, role in enumerate(("control", "region", "control_mean", "estimate", "treated"), start=3):
        for _, rows in series[series["role"] == role].groupby("group", sort=False):
            draw_line(axis, role, rows, with_markers, zorder)


def draw_line(axis, role, rows, with_markers, zorder):

    # One line, drawn according to what it is
    x, y, color = rows["x"].to_numpy(), rows["y"].to_numpy(), rows["color"].iloc[0]
    marker = {"marker": "o", "markersize": 4.5} if with_markers else {}
    if role == "control":
        axis.plot(x, y, color=CONTROL_COLOR, alpha=0.8, linewidth=0.8, zorder=zorder)
    elif role == "region":
        axis.plot(x, y, color=series_color(color), alpha=0.6, linewidth=0.9, zorder=zorder)
    elif role == "control_mean":
        axis.plot(x, y, color=CONTROL_MEAN_COLOR, linewidth=1.5, zorder=zorder, **marker)
    elif role == "treated":
        axis.plot(x, y, color=series_color(color), linestyle=series_linestyle(color), linewidth=1.5, zorder=zorder, **marker)
    else:
        # An estimate with its confidence interval, a black line in a light band: a band over
        # each run of periods that have an interval (a bar for a single period, which a band
        # cannot show), and a square instead of a circle where there is none
        has_interval = ~(rows["lower"].isna() | rows["upper"].isna()).to_numpy()
        lower, upper = (rows[name].to_numpy(dtype=float, na_value=np.nan) for name in ("lower", "upper"))
        for run in runs_of(has_interval):
            if len(run) == 1:
                axis.vlines(x[run], lower[run], upper[run], linewidth=7, zorder=zorder - 0.5, **ESTIMATE_BAND)
            else:
                axis.fill_between(x[run], lower[run], upper[run], linewidth=0, zorder=zorder - 0.5, **ESTIMATE_BAND)
        axis.plot(x, y, color=ESTIMATE_COLOR, linewidth=1.5, zorder=zorder)
        axis.plot(x[has_interval], y[has_interval], color=ESTIMATE_COLOR, linestyle="none", marker="o", markersize=5, zorder=zorder)
        axis.plot(x[~has_interval], y[~has_interval], color=ESTIMATE_COLOR, linestyle="none", marker="s", markersize=5, zorder=zorder)


def runs_of(flags):

    # The runs of consecutive true entries, as arrays of positions
    positions = np.flatnonzero(flags)
    return [run for run in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1) if len(run) > 0]


def legend_contents(layout, with_markers):

    # The entries of the legend, as their handles and labels: one per label of the lines, the
    # coloured lines first (in the order of their colours), then the average of the control
    # regions, then the control regions; then the other marks (confidence band, estimates
    # without an interval, vertical reference lines)
    order = {"estimate": 1, "treated": 1, "region": 1, "control_mean": 2, "control": 3}
    entries = layout.series[["label", "role", "color"]].drop_duplicates()
    entries = sorted(entries.itertuples(index=False), key=lambda entry: (order[entry.role], entry.color))
    first_of_label = {}
    for entry in entries:
        first_of_label.setdefault(entry.label, entry)
    labels = list(first_of_label)
    handles = [legend_handle(entry, with_markers) for entry in first_of_label.values()]
    for kind, label in layout.legend_extras:
        if kind == "band":
            handles.append(Patch(linewidth=0, **ESTIMATE_BAND))
        elif kind == "no_interval":
            handles.append(Line2D([], [], color=ESTIMATE_COLOR, linestyle="none", marker="s", markersize=5))
        else:
            handles.append(Line2D([], [], **TREATMENT_LINE))
        labels.append(label)
    return handles, labels


def legend_handle(entry, with_markers):

    # The line (and marker) that stands for an entry in the legend
    if entry.role == "control":
        return Line2D([], [], color=CONTROL_COLOR, linewidth=1.1)
    color = {"control_mean": CONTROL_MEAN_COLOR, "estimate": ESTIMATE_COLOR}.get(entry.role) or series_color(entry.color)
    marker = "o" if entry.role == "estimate" or (with_markers and entry.role != "region") else None
    return Line2D([], [], color=color, linestyle=series_linestyle(entry.color) if entry.role == "treated" else "-", linewidth=1.5,
                  marker=marker, markersize=4.5)


###########################################################################################
# Section 3: Axis ticks                                                                   #
###########################################################################################

def axis_ticks(layout, panel_width):

    # Ticks of the horizontal axis that fit in a panel of the given width, and their labels. For
    # a period axis: the labels of the dates, at every k-th period. For an event study: whole
    # numbers of periods, at multiples of a round step.
    if layout.xticks is not None:
        positions, labels = layout.xticks
        if not positions:
            return None, None
        label_width = 0.075 * (max(map(len, labels)) + 2)
        step = max(1, math.ceil(len(positions) / max(2, math.floor(panel_width / label_width))))
        return positions[::step], labels[::step]
    first_x, last_x = int(layout.series["x"].min()), int(layout.series["x"].max())
    max_ticks = max(2, math.floor(panel_width / 0.4))
    step = next(size for size in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 10**9) if (last_x - first_x) / size + 1 <= max_ticks)
    ticks = list(range(math.ceil(first_x / step) * step, last_x + 1, step))
    return ticks, [str(tick).replace("-", "\N{MINUS SIGN}") for tick in ticks]
