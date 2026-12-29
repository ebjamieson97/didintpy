###########################################################################################
# plots.py: the object that didint_plot() returns and the layouts of its plots            #
#                                                                                         #
#   Section 1: DiDIntPlot                                                                 #
#   Section 2: Display                                                                    #
#   Section 3: Plot layouts: the arguments of plot() and what each plot shows             #
#   Section 4: Event study layout                                                         #
#   Section 5: Conditional parallel trends layouts                                        #
#   Section 6: Layouts of changes: conditional2, integrated and integrated2               #
#                                                                                         #
# The layouts are plain tables of lines and reference marks. They are drawn by            #
# draw_plot.py, which is only imported, together with Matplotlib, when a plot is drawn.   #
###########################################################################################

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ._messages import DiDIntError, join
from .common_computation import missing
from .data_checks import as_list, is_number, label_string
from .estimate_didint import custom_sort_order
from .results import float_column

###########################################################################################
# Section 1: DiDIntPlot                                                                   #
###########################################################################################

@dataclass(frozen=True, eq=False, repr=False)
class DiDIntPlot:
    """The data that `didint_plot` prepares, which are drawn with the method `plot`. Printing them shows a summary.

    Attributes
    ----------
    conditional : pandas.DataFrame
        The mean outcome of each region and period, adjusted for covariates (``lambda``), by `ccc` option.
    conditional2 : pandas.DataFrame
        For each `ccc` option and treated region, the change in ``lambda`` of that region and of its control regions
        since the period before its treatment (``delta``).
    integrated : pandas.DataFrame
        For each treated region, the change in the predicted outcome of that region and of its control regions since
        the previous period, at the treated region's covariate means (``delta``).
    integrated2 : pandas.DataFrame
        The same change measured from the period before the treated region's treatment.
    event : pandas.DataFrame
        The event study estimates by `ccc` option and period relative to treatment.
    event_lambdas : pandas.DataFrame
        The ``lambda`` of each treated region behind ``event``, by `ccc` option and period relative to treatment
        (``time_since_treatment``), with the region's number of observations (``n``).
    specs : namedtuple
        The specification (``outcome``, ``plot_types``, ``ccc``, ``covariates``, ``treated_regions`` with their
        ``treatment_times`` and ``treatment_periods``, ``notyet``, ``weights``, ``ci``, the period length and date
        range, and so on).

    Notes
    -----
    There is one table for each kind of plot, described under "Returns" in `didint_plot`. A table is empty if that
    kind of plot data was not prepared.

    Examples
    --------
    >>> x = didint_plot("coll", "state", "year", data, treated_regions=regions, treatment_times=times,
    ...                 covariates=["asian", "black", "male"])
    >>> x.plot()                               # conditional parallel trends, one panel per ccc option
    >>> x.plot(plot_type="integrated")         # integrated parallel trends, one panel per treated region
    >>> # Two treated regions next to their control regions, under ccc = "hom"
    >>> figure = x.plot(facet="region", ccc="hom", treated_regions=["71", "58"])
    >>> figure.savefig("trends.png")
    """

    conditional: pd.DataFrame
    conditional2: pd.DataFrame
    integrated: pd.DataFrame
    integrated2: pd.DataFrame
    event: pd.DataFrame
    event_lambdas: pd.DataFrame
    specs: tuple

    def plot(self, *, plot_type=None, treated_regions=None, ccc=None, window=None, facet="ccc", controls="average",
             weights=None, groupmin=3, ncols=None, size=None, title=None, theme=None):
        """Draw one of the plots of the data, as a Matplotlib figure.

        Parameters
        ----------
        plot_type : str, optional
            One of the kinds of plot data that the object holds:

            - ``"event"``: the event study, one panel per `ccc` option.
            - ``"conditional"``: the conditional parallel trends, the mean outcome (adjusted for covariates) by period
              (see `facet`).
            - ``"conditional2"``: the conditional parallel trends as changes since the pre-treatment period, one panel
              per treated region and `ccc` option: the change in the treated region's adjusted mean outcome since the
              period before its treatment, next to the average change of its control regions.
            - ``"integrated"``: the integrated parallel trends of ``ccc="int"``, one panel per treated region, as
              changes since the previous period.
            - ``"integrated2"``: the same as changes since the pre-treatment period.

            In ``"conditional2"`` and ``"integrated2"`` both lines are zero in the pre-treatment period. The gap between
            them is the treated region's ATT in each treated period, as `didint` estimates it, and a placebo estimate in
            each period before treatment, which is close to zero if the trends were parallel before treatment.

            By default the conditional parallel trends if the object has them, otherwise the first kind that it has.
        treated_regions : str, number or list, optional
            The treated region(s) to show. By default all of them.
        ccc : str or list of str, optional
            The `ccc` option(s) to show in an event study or a conditional parallel trends plot. By default all of those
            in the data. The integrated parallel trends plots are those of ``"int"``.
        window : tuple, optional
            A pair ``(first, last)`` that limits the horizontal axis: periods relative to treatment for an event study,
            period numbers (the ``period`` column) otherwise.
        facet : {"ccc", "region"}, default "ccc"
            For ``plot_type="conditional"``: ``"ccc"`` draws one panel per `ccc` option with a line for every region;
            ``"region"`` draws one panel per treated region and `ccc` option (a row of panels per treated region),
            comparing the treated region with its control regions. ``"conditional2"`` is always drawn that way. `ccc`
            selects the options in both.
        controls : {"average", "separate"}, default "average"
            In the panels of a treated region (every plot type except ``"event"`` and ``"conditional"`` with
            ``facet="ccc"``): ``"average"`` draws one line for the average of the control regions, ``"separate"`` a line
            for each control region.
        weights : bool, optional
            Whether the average of the control regions weights them by their numbers of observations (True, the
            default) or equally (False). For an event study: whether the treated regions are weighted by their numbers
            of observations; the default is the choice made in `didint_plot`.
        groupmin : int, default 3
            Event study: the smallest number of treated regions behind an estimate for its confidence interval to be
            drawn. Intervals that rest on very few regions are too wide to be of use.
        ncols : int, optional
            Number of columns of panels. By default one per `ccc` option when the panels are those of treated regions
            under several options, otherwise about the square root of the number of panels.
        size : tuple, optional
            Size of the figure, as ``(width, height)`` in inches.
        title : str, optional
            Title of the figure; ``""`` for none.
        theme : dict, optional
            Matplotlib settings (rcParams) that replace the default look; ``{}`` uses your own current settings.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, created with pyplot: ``matplotlib.pyplot.show()`` displays it and its method ``savefig`` saves
            it.

        Notes
        -----
        The control regions of a treated region are the never-treated regions and, if `didint_plot` was called with
        ``notyet=True``, the regions of later cohorts while they are not yet treated, as in `didint`. Panels of treated
        regions are ordered from the earliest treated region to the latest. A dashed vertical line marks the first
        treated period.
        """
        layout = plot_layout(self, plot_type=plot_type, treated_regions=treated_regions, ccc=ccc, facet=facet, controls=controls,
                             weights=weights, window=window, groupmin=groupmin, title=title)
        if ncols is not None and not (is_number(ncols) and ncols == int(ncols) and ncols >= 1):
            raise DiDIntError("'ncols' must be at least 1.")
        try:
            from .draw_plot import draw_layout
        except ImportError as error:
            raise ImportError("Drawing a plot needs Matplotlib. Install it with: pip install \"didintpy[plot]\"") from error
        return draw_layout(layout, None if ncols is None else int(ncols), size, theme)

    def summary(self):
        """The printed summary, as a string."""
        return summary_text(self)

    def __repr__(self):
        return summary_text(self)


###########################################################################################
# Section 2: Display                                                                      #
###########################################################################################

# The kinds of plot data of didint_plot() and of plots of plot(), each with its table in a
# DiDIntPlot
PLOT_TYPES = ["event", "conditional", "conditional2", "integrated", "integrated2"]

# The ccc options in the order of their panels, and the titles of the panels
PLOT_CCC_ORDER = ["none", "hom", "time", "region", "add", "int"]
PLOT_CCC_LABELS = {"none": "No covariates (ccc = \"none\")", "hom": "Homogeneous (ccc = \"hom\")",
                   "time": "Time-varying (ccc = \"time\")", "region": "Region-varying (ccc = \"region\")",
                   "add": "Two one-way (ccc = \"add\")", "int": "Two-way (ccc = \"int\")"}


def available_plot_types(plot):

    # The kinds of plots that the data of a DiDIntPlot allow
    return [kind for kind in PLOT_TYPES if len(getattr(plot, kind)) > 0]


def wrapped_list(items, indent, width=72):

    # The items separated by commas, on lines of at most `width` characters, with the lines
    # after the first one indented
    lines, line = [], ""
    for item in items:
        if line and len(line) + 2 + len(item) > width:
            lines.append(line + ",")
            line = item
        else:
            line = f"{line}, {item}" if line else item
    return ("\n" + " " * indent).join([*lines, line])


def summary_text(plot):

    # Summary: the specification and the tables of plot data
    specs = plot.specs
    lines = ["DID-INT plot data", f"  Outcome:          {specs.outcome}"]
    if specs.covariates:
        lines.append(f"  Covariates:       {', '.join(specs.covariates)}")
    lines.append(f"  ccc options:      {', '.join(sorted(specs.ccc, key=PLOT_CCC_ORDER.index))}")
    if not specs.treated_regions:
        lines.append(f"  Treated regions:  not specified (treatment times: {', '.join(specs.treatment_times)})")
    else:
        treated = [f"{r} ({t})" for r, t in zip(specs.treated_regions, specs.treatment_times)]
        lines += [f"  Treated regions:  {wrapped_list(treated, 20)}",
                  "  Controls:         " + ("never-treated and not-yet-treated regions" if specs.notyet else "never-treated regions")]
    lines += [f"  Periods:          {specs.period}, from {specs.start_date} to {specs.end_date}", "",
              "Tables of plot data, each drawn with .plot(plot_type=...) (see help(DiDIntPlot))"]
    kinds = available_plot_types(plot)
    width = max(map(len, kinds), default=0)
    for kind in kinds:
        table = getattr(plot, kind)
        lines.append(f"  {kind.ljust(width)}   {len(table)} rows: {', '.join(table.columns)}")
    return "\n".join(lines)


###########################################################################################
# Section 3: Plot layouts: the arguments of plot() and what each plot shows               #
###########################################################################################

@dataclass
class PlotLayout:

    # What a plot shows, independently of the plotting package that draws it.
    #   title, subtitle: the title of the figure and a second line under it (may be empty)
    #   panels:  the titles of the panels, in order
    #   series:  one row per point, with the panel (its number, from 0), the line the point
    #            belongs to (`group`), the entry of the legend that the line belongs to (`label`),
    #            what the line is (`role`: "estimate", "treated", "region", "control" or
    #            "control_mean"), the number of its colour among the coloured lines (`color`, from
    #            1; 0 for control lines; a treated region keeps its number whichever treated
    #            regions are shown), its coordinates (`x`, `y`) and, for an event study, the
    #            confidence bounds (`lower`, `upper`)
    #   vlines:  the vertical reference lines (first treated periods), by panel
    #   xticks:  for a period axis, the period numbers and the labels of their dates
    #   legend_extras: entries of the legend for marks other than the lines, as (kind, label),
    #            where the kind is "band" (confidence interval), "no_interval" (estimate without
    #            one) or "vline" (vertical reference line)
    #   ncols:   the number of columns of panels that suits the plot (a grid of treated regions by
    #            ccc options has one column per option), or None to let the drawing decide
    plot_type: str
    title: str
    subtitle: str
    xlabel: str
    ylabel: str
    legend_title: str
    panels: list
    series: pd.DataFrame
    vlines: pd.DataFrame
    xticks: tuple | None
    legend_extras: list
    ncols: int | None = None


@dataclass
class Series:

    # Collects the lines of a layout, for its table of series
    points: list = field(default_factory=list)

    def add_line(self, panel, group, label, role, color, x, y, lower=None, upper=None):

        # Add the points of one line
        x, y = list(x), list(y)
        self.points.append((panel, group, label, role, color, x, y, lower or [missing] * len(x), upper or [missing] * len(x)))

    def table(self):
        def repeated(position):
            return [line[position] for line in self.points for _ in line[5]]

        def joined(position):
            return [value for line in self.points for value in line[position]]

        return pd.DataFrame({"panel": np.array(repeated(0), dtype=np.int64), "group": pd.Series(repeated(1), dtype=object),
                             "label": pd.Series(repeated(2), dtype=object), "role": pd.Series(repeated(3), dtype=object),
                             "color": np.array(repeated(4), dtype=np.int64), "x": np.array(joined(5), dtype=np.int64),
                             "y": np.array(joined(6), dtype=float), "lower": float_column(joined(7)), "upper": float_column(joined(8))})


def vertical_lines(panels, x):

    # The table of vertical reference lines
    return pd.DataFrame({"panel": np.array(panels, dtype=np.int64), "x": np.array(x, dtype=np.int64)})


def plot_layout(plot, *, plot_type=None, treated_regions=None, ccc=None, facet="ccc", controls="average", weights=None,
                window=None, groupmin=3, title=None):

    # The layout of the plot that the arguments of plot() ask for
    plot_type = check_plot_type(plot, plot_type)
    treated = selected_treated_regions(plot, treated_regions)
    facet = str(facet).strip().lower()
    if facet not in ("ccc", "region"):
        raise DiDIntError("'facet' must be \"ccc\" or \"region\".")
    controls = str(controls).strip().lower()
    if controls not in ("average", "separate"):
        raise DiDIntError("'controls' must be \"average\" or \"separate\".")
    window = check_window(window)

    if plot_type == "event":
        layout = event_layout(plot, treated, ccc, weights, groupmin)
    elif plot_type == "conditional" and facet == "ccc":
        layout = conditional_layout(plot, treated, ccc)
    elif plot_type == "conditional":
        layout = conditional_region_layout(plot, treated, ccc, controls, weights is None or bool(weights))
    else:
        layout = changes_layout(plot, plot_type, treated, ccc, controls, weights is None or bool(weights))
    layout = apply_window(layout, window)

    # A title given by the user replaces the title and the line under it
    return layout if title is None else replace(layout, title=str(title), subtitle="")


# What each kind of plot data needs from didint_plot(), for the message when it is missing
PLOT_TYPE_NEEDS = {"event": "the treated regions",
                   "conditional": "a 'ccc' option other than \"int\"",
                   "conditional2": "the treated regions and a 'ccc' option other than \"int\"",
                   "integrated": "the treated regions and \"int\" among the 'ccc' options",
                   "integrated2": "the treated regions and \"int\" among the 'ccc' options"}


def check_plot_type(plot, plot_type):

    # The plot type asked for, or the default one for the data: the conditional parallel trends
    # if the data have them, otherwise the first kind that they have
    available = available_plot_types(plot)
    if not available:
        raise DiDIntError("The plot data are empty.")
    if plot_type is None:
        return "conditional" if "conditional" in available else available[0]
    plot_type = str(plot_type).strip().lower()
    if plot_type not in PLOT_TYPES:
        raise DiDIntError(f"'plot_type' must be one of: {', '.join(quoted(PLOT_TYPES))}.")
    if plot_type in available:
        return plot_type
    raise DiDIntError(f"The data for plot_type = \"{plot_type}\" were not prepared. Call didint_plot() with plot_type = \"all\" (the "
                      f"default) or including \"{plot_type}\"; these data need {PLOT_TYPE_NEEDS[plot_type]}.")


def quoted(items):
    return [f'"{item}"' for item in items]


def selected_treated_regions(plot, treated_regions):

    # The treated regions to show: all of them, or those given in `treated_regions` (a single
    # value or a list, of strings or numbers)
    known = plot.specs.treated_regions
    if treated_regions is None:
        return known
    if not known:
        raise DiDIntError("'treated_regions' cannot be used here: the treated regions were not given to didint_plot().")
    selected = list(dict.fromkeys(label_string(r) for r in as_list(treated_regions)))
    if not selected:
        raise DiDIntError("'treated_regions' is empty.")
    unknown = [r for r in selected if r not in known]
    if unknown:
        raise DiDIntError(f"Not among the treated regions of the plot data: {join(unknown)}. The treated regions are: {join(known)}.")
    # in the order of the plot data
    return [r for r in known if r in selected]


def lower_case_options(ccc):

    # The ccc option(s) of an argument, in lower case and without blanks
    return list(dict.fromkeys("".join(str(option).lower().split()) for option in as_list(ccc)))


def selected_ccc(available, ccc):

    # The ccc options to show, in the order of the panels: those in the data, or those given in `ccc`
    available = sorted(available, key=PLOT_CCC_ORDER.index)
    if ccc is None:
        return available
    selected = lower_case_options(ccc)
    if selected == ["all"]:
        return available
    unknown = [option for option in selected if option not in available]
    if unknown:
        raise DiDIntError(f"No data to plot for ccc = {', '.join(quoted(unknown))}. The options that can be plotted here are: "
                          f"{join(available)}.")
    return [option for option in available if option in selected]


def grid_panel_title(plot, r, option, n_options):

    # Title of the panel of treated region r under a ccc option, in a plot of n_options options
    # (the option is named only when there are several; `option` is None for "int")
    region_title = treated_region_title(plot, r)
    return region_title if n_options == 1 else f"{region_title}, {ccc_subtitle(option)}"


def grid_columns(options):

    # A grid of treated regions by ccc options has a column per option
    return None if len(options) == 1 else len(options)


def check_window(window):

    # `window` as a pair of numbers (first, last), or None
    if window is None:
        return None
    if (not isinstance(window, (Sequence, np.ndarray)) or isinstance(window, str) or len(window) != 2
            or not all(is_number(w) for w in window) or not window[0] <= window[1]):
        raise DiDIntError("'window' must be a pair of numbers (first, last), with first <= last.")
    return window[0], window[1]


def apply_window(layout, window):

    # Keep what lies within the window of the horizontal axis
    if window is None:
        return layout
    first, last = window
    series = layout.series[layout.series["x"].between(first, last)].reset_index(drop=True)
    if len(series) == 0:
        raise DiDIntError(f"No data within 'window' = ({first}, {last}).")
    xticks = layout.xticks
    if xticks is not None:
        inside = [(period, label) for period, label in zip(*xticks) if first <= period <= last]
        xticks = ([period for period, _ in inside], [label for _, label in inside])
    # the legend only explains marks that are still there
    vlines = layout.vlines[layout.vlines["x"].between(first, last)].reset_index(drop=True)
    present = {"band": series["lower"].notna().any(), "no_interval": series["lower"].isna().any(), "vline": len(vlines) > 0}
    legend_extras = [(kind, label) for kind, label in layout.legend_extras if present[kind]]
    return replace(layout, series=series, vlines=vlines, xticks=xticks, legend_extras=legend_extras)


def is_adjusted(plot, options):

    # Whether the outcome shown is adjusted for covariates: not without covariates, nor when only
    # ccc = "none" is shown
    return len(plot.specs.covariates) > 0 and any(option != "none" for option in options)


def outcome_label(plot, options, prefix=""):

    # Label of a vertical axis that shows the outcome (`prefix` precedes its name)
    return prefix + plot.specs.outcome + (" (covariate-adjusted)" if is_adjusted(plot, options) else "")


def ccc_subtitle(option):

    # The line under the title of a plot that shows a single ccc option
    return f"ccc = \"{option}\""


def sorted_regions(regions):
    return sorted(regions, key=custom_sort_order)


def period_ticks(plot, periods):

    # The period numbers that are plotted, with the labels of their dates
    periods = sorted({int(period) for period in periods})
    return periods, [plot.specs.period_labels[period] for period in periods]


def by_treatment_time(plot, treated):

    # The treated regions from the earliest treated to the latest (those treated at the same
    # time in the order of their names), the order of their panels
    period = dict(zip(plot.specs.treated_regions, plot.specs.treatment_periods))
    return sorted(treated, key=lambda r: (period[r], custom_sort_order(r)))


def treated_region_title(plot, r):

    # Title of the panel of a treated region: the region and when it is first treated
    time = dict(zip(plot.specs.treated_regions, plot.specs.treatment_times))
    return f"{r} (treated {time[r]})"


def control_mean_label(weights):
    return "Control regions (mean, weighted by observations)" if weights else "Control regions (mean)"


###########################################################################################
# Section 4: Event study layout                                                           #
###########################################################################################

def event_layout(plot, treated, ccc, weights, groupmin):

    # One panel per ccc option: the mean of the treated regions' lambdas by period relative to
    # treatment, with its confidence interval where at least `groupmin` treated regions are
    # behind it (an interval from very few regions is too wide to be of use). When only some of
    # the treated regions are selected (or another weighting is asked for), the means are
    # computed again from the lambdas of those regions.
    from .didint_plot import event_study_data

    specs = plot.specs
    weights = specs.weights if weights is None else bool(weights)
    if treated == specs.treated_regions and weights == specs.weights:
        table = plot.event
    else:
        table = event_study_data(plot.event_lambdas[plot.event_lambdas["region"].isin(treated)], weights, specs.ci, specs.hc)
    options = selected_ccc(table["ccc"].unique().tolist(), ccc)

    series = Series()
    for panel, option in enumerate(options):
        rows = table[table["ccc"] == option]
        enough = rows["ngroup"] >= groupmin
        lower, upper = ([value if has else missing for value, has in zip(rows[name], enough)] for name in ("ci_lower", "ci_upper"))
        series.add_line(panel, option, "Mean of the treated regions", "estimate", 1, rows["time_since_treatment"], rows["y"],
                        lower=lower, upper=upper)
    series = series.table()
    vlines = vertical_lines(range(len(options)), [0] * len(options))

    # The legend explains the band and, if some estimates have no interval, their marker
    legend_extras = [] if series["lower"].isna().all() else [("band", f"{100 * specs.ci:.10g}% confidence interval")]
    if series["lower"].isna().any():
        legend_extras.append(("no_interval", f"No interval (fewer than {max(groupmin, 2)} treated regions)"))
    return PlotLayout("event", "Event study", "", "Periods relative to treatment", outcome_label(plot, options), "",
                      [PLOT_CCC_LABELS[option] for option in options], series, vlines, None, legend_extras)


###########################################################################################
# Section 5: Conditional parallel trends layouts                                          #
###########################################################################################

def conditional_title(plot, options):

    # Title of the plots of the lambdas themselves
    return (f"Conditional parallel trends: {plot.specs.outcome} means"
            + (" (covariate-adjusted)" if is_adjusted(plot, options) else "") + " by period")


def conditional_layout(plot, treated, ccc):

    # One panel per ccc option, with the lambdas of every region as a line (Karim & Webb 2026,
    # eq. 45). The selected treated regions are each in their own colour and the regions that
    # are never treated are drawn as control regions; treated regions that are not selected, and
    # regions treated throughout, are left out. When the treated regions are not known, every
    # region is drawn alike. Vertical lines mark the first treated periods.
    specs = plot.specs
    rows = plot.conditional
    options = selected_ccc(rows["ccc"].unique().tolist(), ccc)
    known = len(specs.treated_regions) > 0

    # A colour for each treated region, which it keeps when only some of them are selected
    color = {r: i for i, r in enumerate(sorted_regions(specs.treated_regions), start=1)}

    series = Series()
    for panel, option in enumerate(options):
        for region, region_rows in rows[rows["ccc"] == option].groupby("region", sort=False):
            region_rows = region_rows.sort_values("period")
            x, y = region_rows["period"], region_rows["lambda"]
            if not known:
                series.add_line(panel, region, "Regions", "region", 1, x, y)
            elif region in treated:
                series.add_line(panel, region, region, "treated", color[region], x, y)
            elif region not in specs.treated_regions:
                series.add_line(panel, region, "Control regions", "control", 0, x, y)
    series = series.table()

    # First treated periods of the selected treated regions (or all treatment periods)
    treatment_periods = specs.treatment_periods
    if known:
        treatment_periods = [period for r, period in zip(specs.treated_regions, specs.treatment_periods) if r in treated]
    treatment_periods = sorted(set(treatment_periods))
    vlines = vertical_lines([panel for panel in range(len(options)) for _ in treatment_periods], treatment_periods * len(options))
    return PlotLayout("conditional", conditional_title(plot, options), "", "Time", outcome_label(plot, options),
                      "Treated region" if known else "", [PLOT_CCC_LABELS[option] for option in options], series, vlines,
                      period_ticks(plot, series["x"]),
                      [("vline", "First treated period" if len(treatment_periods) == 1 else "First treated periods")])


def control_regions_of(plot, regions):

    # The control regions of a treated region r, as a function of the period: among `regions`, the
    # never-treated regions and, with `notyet`, the regions of later cohorts that are not yet
    # treated in that period, as in didint().
    from .didint_plot import control_regions_function

    specs = plot.specs
    return control_regions_function(regions, specs.treated_regions, specs.treatment_periods, specs.notyet)


def average_of_controls(lambda_, n, controls_at, periods, weights):

    # The line of the average control region, built from changes, as didint() compares the
    # change of a treated region with the average of its controls' changes. It starts at the
    # controls' average lambda in the first period, and each later period adds the average of
    # the controls' changes since the previous period: over the controls of that period
    # (`controls_at(period)`) observed in both periods, weighted by their numbers of
    # observations in the two periods or equally. With the same controls and weights in every
    # period this is the average of the controls' lambdas. Unlike an average of the lambdas,
    # it does not move when the set of controls or their weights change, nor with shifts of
    # the lambdas that are constant within a region.
    # Where no control has a change (a gap in the data), the line starts again from the
    # controls' average lambda.
    # `lambda_` and `n` are dictionaries keyed by (region, period). Returns the periods that
    # have a value, and the values.
    out_periods, values = [], []
    level = None
    for period in periods:
        regions = controls_at(period)
        changing = [c for c in regions if (c, period) in lambda_ and (c, period - 1) in lambda_]
        if level is not None and changing:
            w = [n[c, period] + n[c, period - 1] for c in changing] if weights else None
            level += np.average([lambda_[c, period] - lambda_[c, period - 1] for c in changing], weights=w)
        else:
            observed = [c for c in regions if (c, period) in lambda_]
            if not observed:
                level = None
                continue
            w = [n[c, period] for c in observed] if weights else None
            level = np.average([lambda_[c, period] for c in observed], weights=w)
        out_periods.append(period)
        values.append(level)
    return out_periods, values


def conditional_region_layout(plot, treated, ccc, controls, weights):

    # One panel per treated region (the earliest treated first) and ccc option, a row of panels
    # per treated region: the lambdas of the treated region and of its control regions, the latter
    # as one line per control region or as their average (see average_of_controls). A region
    # that is not yet treated is a control up to the period before its treatment.
    specs = plot.specs
    if not specs.treated_regions:
        raise DiDIntError("facet = \"region\" needs the treated regions: call didint_plot() with 'treated_regions' or 'gvar'.")
    options = selected_ccc(plot.conditional["ccc"].unique().tolist(), ccc)
    treatment_period = dict(zip(specs.treated_regions, specs.treatment_periods))

    # The lambdas, numbers of observations, periods and control regions under each option
    by_option = {}
    for option in options:
        rows = plot.conditional[plot.conditional["ccc"] == option]
        keys = list(zip(rows["region"], rows["period"].tolist()))
        by_option[option] = (dict(zip(keys, rows["lambda"].tolist())), dict(zip(keys, rows["n"].tolist())),
                             sorted(rows["period"].unique().tolist()), control_regions_of(plot, rows["region"].unique().tolist()))

    series, line_periods, panel_titles = Series(), [], []
    for r in by_treatment_time(plot, treated):
        for option in options:
            lambda_, n, periods, controls_at = by_option[option]
            panel = len(panel_titles)
            panel_titles.append(grid_panel_title(plot, r, option, len(options)))
            line_periods.append(treatment_period[r])

            if controls == "average":
                mean_periods, mean_values = average_of_controls(lambda_, n, lambda period, r=r, at=controls_at: at(r, period), periods,
                                                                weights)
                series.add_line(panel, "Control regions", control_mean_label(weights), "control_mean", 0, mean_periods, mean_values)
            else:
                control_periods = {}
                for period in periods:
                    for c in controls_at(r, period):
                        if (c, period) in lambda_:
                            control_periods.setdefault(c, []).append(period)
                for c in sorted_regions(control_periods):
                    series.add_line(panel, c, "Control regions", "control", 0, control_periods[c],
                                    [lambda_[c, period] for period in control_periods[c]])
            own_periods = [period for period in periods if (r, period) in lambda_]
            series.add_line(panel, r, "Treated region", "treated", 1, own_periods, [lambda_[r, period] for period in own_periods])
    series = series.table()
    subtitle = ccc_subtitle(options[0]) if len(options) == 1 else ""
    return PlotLayout("conditional", conditional_title(plot, options), subtitle, "Time", outcome_label(plot, options), "",
                      panel_titles, series, vertical_lines(range(len(panel_titles)), line_periods), period_ticks(plot, series["x"]),
                      [("vline", "First treated period")], grid_columns(options))


###########################################################################################
# Section 6: Layouts of changes: conditional2, integrated and integrated2                 #
###########################################################################################

def with_base_period(periods, values, base):

    # The points of a line of changes since the period `base`, with the point of `base` itself,
    # where the change is zero
    periods, values = list(periods), list(values)
    position = sum(period < base for period in periods)
    return periods[:position] + [base] + periods[position:], values[:position] + [0.0] + values[position:]


def changes_layout(plot, plot_type, treated, ccc, controls, weights):

    # One panel per treated region r, the earliest treated first: the change in the outcome of r
    # next to the changes of its control regions, from the table of the plot type.
    #   "conditional2": the change in lambda since the period before the treatment of r, under
    #                   the ccc options other than "int"; with several options, one panel per
    #                   treated region and option, a row of panels per treated region
    #   "integrated":   the change in the predicted outcome since the previous period, at the
    #                   covariate means of r (Karim & Webb 2026, eqs. 36-38)
    #   "integrated2":  the same since the period before the treatment of r
    # In the two plots of changes since the period before treatment, the change is zero in
    # that period for every region, and the treated region's change minus the average of its
    # controls is ATT(r,t) in every treated period t and a placebo estimate before treatment.
    # The controls are drawn as their average in each period, weighted by their numbers of
    # observations in the two periods (the weights of didint()) or equally, or as one line per
    # control region.
    rows = getattr(plot, plot_type)
    since_base = plot_type != "integrated"
    if plot_type == "conditional2":
        options = selected_ccc(rows["ccc"].unique().tolist(), ccc)
        treated_column = "treated_region"
        title = "Conditional parallel trends: changes since the pre-treatment period"
        subtitle = ccc_subtitle(options[0]) if len(options) == 1 else ""
        ylabel = outcome_label(plot, options, prefix="Change in ")
    else:
        if ccc is not None and lower_case_options(ccc) not in (["int"], ["all"]):
            raise DiDIntError("The integrated parallel trends plot is that of ccc = \"int\"; 'ccc' cannot select another option.")
        options = [None]
        treated_column = "treated_region_covars"
        title = "Integrated parallel trends: changes since the " + ("pre-treatment period" if since_base else "previous period")
        subtitle, ylabel = "", "Change in predicted " + plot.specs.outcome

    series, line_periods, panel_titles = Series(), [], []
    for r in by_treatment_time(plot, treated):
        of_region = rows[rows[treated_column] == r].sort_values("period", kind="stable")
        for option in options:
            region_rows = of_region if option is None else of_region[of_region["ccc"] == option]
            own = region_rows[region_rows["region"] == r]
            others = region_rows[region_rows["region"] != r]
            if len(own) == 0:
                continue
            panel = len(panel_titles)
            panel_titles.append(grid_panel_title(plot, r, option, len(options)))
            line_periods.append(int(own["treat_period"].iloc[0]))

            def line(periods, values, own=own):
                return with_base_period(periods, values, int(own["base_period"].iloc[0])) if since_base else (periods, values)

            if controls == "average":
                w = others["n"] if weights else pd.Series(1, index=others.index)
                total = (others["delta"] * w).groupby(others["period"]).sum()
                means = total / w.groupby(others["period"]).sum()
                if len(means) > 0:
                    series.add_line(panel, "Control regions", control_mean_label(weights), "control_mean", 0, *line(means.index, means))
            else:
                for c in sorted_regions(others["region"].unique().tolist()):
                    control_rows = others[others["region"] == c]
                    series.add_line(panel, c, "Control regions", "control", 0, *line(control_rows["period"], control_rows["delta"]))
            series.add_line(panel, r, "Treated region", "treated", 1, *line(own["period"], own["delta"]))
    if not panel_titles:
        raise DiDIntError(f"No data of plot_type = \"{plot_type}\" for the selected treated regions.")
    series = series.table()
    return PlotLayout(plot_type, title, subtitle, "Time", ylabel, "", panel_titles, series,
                      vertical_lines(range(len(panel_titles)), line_periods), period_ticks(plot, series["x"]),
                      [("vline", "First treated period")], grid_columns(options))
