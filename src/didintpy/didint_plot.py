###########################################################################################
# didint_plot.py: data for parallel trends and event study plots (drawn as plots.py       #
# describes)                                                                              #
#                                                                                         #
#   Section 1: didint_plot(), the main function                                           #
#   Section 2: Parallel trends data (conditional and integrated)                          #
#   Section 3: Event study data                                                           #
###########################################################################################

import numpy as np
import pandas as pd
from scipy.special import gammaln, stdtr, stdtrit

from ._messages import DiDIntError, join, warn
from .common_computation import build_observations, compute_hc_covariance, first_stage, ismissing, missing, safe_solve
from .data_checks import (
    as_list,
    check_date_format,
    check_missing_vals,
    check_positive_integer,
    check_treated_regions,
    clean_region_column,
    clean_region_names,
    data_type_check,
    drop_treated_regions_without_window,
    drop_unused_treated_regions,
    gvar_or_treatment_times,
    hc_checks,
    is_number,
    process_covariates,
    select_columns,
    start_end_date_checks,
    validate_and_convert_dates,
    validate_data,
    validate_region_types,
    validate_string_treated_regions,
    validate_treated_regions,
)
from .date_helpers import (
    assume_date_format,
    date_range,
    message_date_label,
    parse_date_to_string_didint,
    perform_date_matching,
    start_date_hint,
)
from .estimate_didint import custom_sort_order, warn_additive_identification
from .plots import PLOT_TYPES, DiDIntPlot
from .results import float_column, make_specs

###########################################################################################
# Section 1: didint_plot(), the main function                                             #
###########################################################################################

def didint_plot(outcome, region, time, data, *,
                gvar=None, treated_regions=None, treatment_times=None,
                date_format=None, covariates=None, factor=None, ref=None, ccc="all", plot_type="all",
                notyet=False, weights=True, ci=0.95,
                freq=None, freq_multiplier=1, start_date=None, end_date=None, hc="hc1"):
    """Prepare the data for parallel trends plots and event study plots.

    The data are returned as a `DiDIntPlot`, which holds one table per kind of plot and draws them with its method
    `plot` (which needs Matplotlib).

    The data for five kinds of plots (the `plot_type` argument) are prepared, all from the first-stage estimates
    lambda(r,t) of Karim & Webb (2026, eq. 45), the mean of the outcome for each region and period, adjusted for
    covariates as each `ccc` option specifies and estimated on all regions as in `didint`:

    - ``"conditional"``: conditional parallel trends, the lambda(r,t) of every region and period under every `ccc`
      option except ``"int"``.
    - ``"conditional2"``: for each treated region, the change in lambda of that region and of its control regions
      since the period before the treated region's treatment (the pre-treatment period). These are the differences
      from which `didint` computes its estimates under staggered adoption.
    - ``"integrated"``: integrated parallel trends (``ccc="int"``), the diagnostic of Karim & Webb (2026, eqs.
      36-38). The outcome is regressed on the covariates separately in every region-period cell. For each treated
      region, the change from one period to the next in the predicted outcome is computed for that region and for
      its control regions, all evaluated at the treated region's covariate means in the later period.
    - ``"integrated2"``: the same changes measured from the pre-treatment period of the treated region, which are
      the integrated differences from which `didint` computes its estimates under ``ccc="int"`` and staggered
      adoption.
    - ``"event"``: event study, the lambda(r,t) of the treated regions averaged by period relative to treatment, for
      each `ccc` option.

    In ``"conditional2"`` and ``"integrated2"``, the change of a treated region minus the average change of its
    control regions is its ATT in a treated period, and a placebo estimate in a period before treatment.

    Under common adoption (every treated region treated at the same time) `didint` compares the periods from
    treatment on with all the pre-treatment periods, not with the period before treatment, so ``"conditional2"``
    and ``"integrated2"`` are not prepared.

    Parameters
    ----------
    outcome : str
        Name of the column with the outcome of interest.
    region : str
        Name of the column with the region of each observation.
    time : str
        Name of the column with the date of each observation: years as numbers, dates, or strings (see
        `date_format`).
    data : pandas.DataFrame
        The data to be used for the analysis. They are not modified.
    gvar : str, optional
        Name of the column with the time of first treatment of each region (missing, 0 or "" for never-treated
        regions). Use either `gvar`, or `treated_regions` and `treatment_times`.
    treated_regions : list of str or numbers, or a single one, optional
        The treated region(s), of the type of the column named by `region`. Every kind of plot data except
        ``"conditional"`` needs the treated regions. For ``"conditional"`` they are optional
        (`treatment_times` is not); with them, the plot tells the treated regions from the control regions.
    treatment_times : list of str, int or date, or a single one, optional
        The treatment times of the `treated_regions`, in the same order. Without `gvar` they are always needed.
    date_format : str, optional
        Date format (for example ``"yyyy"`` or ``"yyyy-mm-dd"``) with which the dates given as strings are read:
        those of the time column, `start_date`, `end_date` and `treatment_times`.
    covariates : list of str, or a single one, optional
        Names of the covariates.
    factor : list of str, or a single one, optional
        The covariates that are categorical although their categories are coded as numbers, for example
        ``factor="education"``. Text and pandas categorical columns are always categorical. A categorical covariate
        becomes one dummy variable for every category but one.
    ref : dict, optional
        For categorical covariates, the category to use as the reference (baseline) category, as
        ``{covariate: category}``. By default the first category in sorted order, or in the order of a pandas
        categorical column.
    ccc : str or list of str, default "all"
        Which versions of DID-INT are used: ``"all"``, or any combination of ``"none"``, ``"hom"``, ``"time"``,
        ``"region"``, ``"add"`` and ``"int"``. ``"none"`` uses the unadjusted means of the outcome. ``"int"`` is the
        option of the integrated parallel trends data (``"integrated"`` and ``"integrated2"``), and every other
        option gives conditional parallel trends data (``"conditional"`` and ``"conditional2"``). The event study
        uses every option given.
    plot_type : str or list of str, default "all"
        The kinds of plot data to prepare: ``"all"``, or any combination of ``"event"``, ``"conditional"``,
        ``"conditional2"``, ``"integrated"`` and ``"integrated2"``. With ``"all"``, the kinds that the other arguments
        do not allow are left out: with `treatment_times` but no treated regions only ``"conditional"`` is prepared
        (with a warning), and under common adoption ``"conditional2"`` and ``"integrated2"`` are not. Asking by name for a kind that
        cannot be prepared is an error.
    notyet : bool, default False
        The control regions of a treated region are the never-treated regions and, with ``notyet=True``, also the
        regions of later cohorts while they are not yet treated, as in `didint`. This applies to
        ``"conditional2"``, ``"integrated"`` and ``"integrated2"``, and to the plots that compare a treated region
        with its control regions.
    weights : bool, default True
        Whether the event study estimates are averages of the regions' means weighted by the regions' numbers of
        observations, for each period relative to treatment, or simple averages.
    ci : float, default 0.95
        The level of the confidence intervals of the event study.
    freq : {"year", "month", "week", "day"}, optional
        The length of a period of the analysis. By default the longest gap between the dates in the data.
    freq_multiplier : int, default 1
        An integer by which `freq` is multiplied; for example, for two-year periods set ``freq="year"`` and
        ``freq_multiplier=2``.
    start_date : str, int or date, optional
        Data before this date are dropped, and it is the starting date of the period grid.
    end_date : str, int or date, optional
        Data after this date are dropped, and it is the end date of the period grid.
        A year stands for its first day: ``end_date=2002`` drops the data after 1 January 2002.
    hc : {"hc0", "hc1", "hc2", "hc3", "hc4"} or 0 to 4, default "hc1"
        The heteroskedasticity-consistent covariance matrix estimator (HCCME) of the event study.

    Returns
    -------
    DiDIntPlot
        It has one DataFrame for each kind of plot data that was prepared, in the attribute of the same name; the
        others are empty. In the parallel trends tables ``time`` is the date of a period and ``period`` its number, counted from 0.

        - ``conditional``: one row per region, period and `ccc` option, with the region's mean outcome in that
          period, residualized by the covariates as the `ccc` option specifies (``lambda``), and the number of
          observations of the region in that period (``n``).
        - ``conditional2``: one row per `ccc` option, treated region (``treated_region``), region (``region``: that
          treated region itself or one of its control regions) and period other than the pre-treatment period of
          ``treated_region`` (``base_period``), with the change in the region's ``lambda`` since that period
          (``delta``), the number of observations of the region in the two periods (``n``), and the period in which
          ``treated_region`` is first treated (``treat_period``).
        - ``integrated``: one row per treated region (``treated_region_covars``), region (``region``: that treated
          region itself or one of its control regions) and period from the second one on, with the change in the
          region's predicted outcome since the previous period, evaluated at the covariate means of
          ``treated_region_covars`` (``delta``), the number of observations of the region in the two periods
          (``n``), and ``treat_period``.
        - ``integrated2``: as ``integrated``, with the change measured from the pre-treatment period of
          ``treated_region_covars`` (``base_period``), for every other period.
        - ``event``: one row per `ccc` option and period relative to treatment (``time_since_treatment``), with the
          mean of the treated regions' ``lambda`` values (``y``), its standard error (``se``), the bounds of its
          confidence interval (``ci_lower``, ``ci_upper``) and the number of treated regions behind it (``ngroup``).

    Raises
    ------
    DiDIntError
        A `ValueError`: an argument or the data cannot be used.

    References
    ----------
    - Karim & Webb (2026). "Good Controls Gone Bad: Difference-in-Differences with Covariates".
      https://arxiv.org/abs/2412.14447

    Examples
    --------
    >>> x = didint_plot("coll", "state", "year", data, treated_regions=regions, treatment_times=times,
    ...                 covariates=["asian", "black", "male"])
    >>> x.event                                   # the event study estimates
    >>> figure = x.plot(plot_type="event")        # a Matplotlib figure
    >>> figure.savefig("event.png")
    """

    # --------------------------------------------------------------------------------------
    # Step 1: Check the arguments
    # --------------------------------------------------------------------------------------

    data_type_check(data)
    date_format = check_date_format(date_format)
    freq_multiplier = check_positive_integer(freq_multiplier, "freq_multiplier")
    if freq is None and freq_multiplier != 1:
        warn("'freq_multiplier' is only used together with 'freq'. It is ignored.")
    notyet, weights = bool(notyet), bool(weights)
    covariates, factor = as_list(covariates), as_list(factor)
    covariates = None if covariates is None else list(dict.fromkeys(covariates))

    # The ccc options
    ccc = list(dict.fromkeys(normalized_options(ccc)))
    ccc_options = ["hom", "time", "region", "int", "add", "none"]
    if ccc == ["all"]:
        ccc = ccc_options
    else:
        for c in ccc:
            if c not in ccc_options:
                raise DiDIntError(f"{c} is not a valid 'ccc' option. Try any combination of: {join(ccc_options)}")

    # The kinds of plot data to prepare. With "all", the kinds that the other arguments do not
    # allow are left out; a kind that is asked for by name and cannot be prepared is an error.
    plot_types, all_types = requested_plot_types(plot_type)
    conditional_ccc = [c for c in ccc if c != "int"]
    for kind in list(plot_types):
        if kind in ("conditional", "conditional2") and not conditional_ccc:
            if not all_types:
                raise DiDIntError(f"plot_type = \"{kind}\" needs a 'ccc' option other than \"int\".")
            plot_types.remove(kind)
        elif kind in ("integrated", "integrated2") and "int" not in ccc:
            if not all_types:
                raise DiDIntError(f"plot_type = \"{kind}\" needs \"int\" among the 'ccc' options.")
            plot_types.remove(kind)

    # Every kind except "conditional" needs to know which regions are treated
    if gvar is None and treatment_times is not None and treated_regions is None:
        if all_types and "conditional" in plot_types:
            warn("Only the conditional parallel trends data are prepared: the other plot data need the treated regions. "
                 "Specify 'treated_regions' (or 'gvar') to include them.")
            plot_types = ["conditional"]
        elif plot_types != ["conditional"]:
            raise DiDIntError("The plot data other than those of plot_type = \"conditional\" need the treated regions: specify "
                              "'treated_regions' (or 'gvar').")

    def wants(kind):
        return kind in plot_types

    # The HC covariance estimator and the confidence level are those of the event study
    hc = hc_checks(hc)
    if not is_number(ci) or (wants("event") and not 0 <= ci < 1):
        raise DiDIntError("'ci' must be between 0 and 1")

    # Region names without spaces around them
    treated_regions = clean_region_names(treated_regions)
    data = clean_region_column(data, region)

    # Treated regions and their treatment times, from gvar or from treated_regions and treatment_times
    needs_treated_regions = plot_types != ["conditional"]
    treated_regions, treatment_times = gvar_or_treatment_times(gvar, treatment_times, treated_regions, data, region,
                                                               event=needs_treated_regions, check="didint_plot")
    has_treated_regions = treated_regions is not None

    start_date = start_end_date_checks(start_date, "start_date", date_format)
    end_date = start_end_date_checks(end_date, "end_date", date_format)

    # --------------------------------------------------------------------------------------
    # Step 2: Clean the data and match its dates to periods
    # --------------------------------------------------------------------------------------

    # Work on a DataFrame that shares the columns of `data`; columns added here are not added to `data`
    data_copy = select_columns(data, outcome, region, time, covariates)

    # Check that the specified columns exist and can be processed
    data_copy, treatment_times = validate_data(data_copy, outcome, region, time, covariates, treatment_times, date_format,
                                               warn_missing_covariates=True)

    # Treated regions (when given) and treatment times as lists of the same length
    treated_regions, treatment_times = check_treated_regions(treated_regions, treatment_times)

    if has_treated_regions:
        # The region column and treated_regions must both be numbers or both be strings
        validate_region_types(treated_regions, data_copy, region)

    # Drop rows with missing values
    data_copy = check_missing_vals(data_copy, region, time, covariates)
    data_copy = data_copy.assign(region_71X9yTx=data_copy[region])

    # Convert dates to dates and keep the data between start_date and end_date
    data_copy, treatment_times, start_date, end_date, all_times, freq = validate_and_convert_dates(
        data_copy, time, treatment_times, date_format, freq, start_date, end_date)

    # Leave out the treated regions that are not in the data, before their treatment times can
    # affect the periods
    if has_treated_regions:
        treated_regions, treatment_times = validate_treated_regions(treated_regions, treatment_times, data_copy)

    # How dates are written in warnings and errors
    message_date = message_date_label(data_copy[time], date_format)

    # Build the period grid and match every date and treatment time to a period on it
    data_copy, treatment_times, treated_regions, period_dates, time_to_index, period = perform_date_matching(
        data_copy, all_times, freq, freq_multiplier, start_date, end_date, treatment_times, treated_regions, message_date)
    if needs_treated_regions and not treated_regions:
        raise DiDIntError("None of the treated regions has a treatment time within the data used (after its first date and no later "
                          "than its last date).")

    # Leave out the treated regions that enter no estimate, as didint() does
    if has_treated_regions and len(set(treatment_times)) > 1:
        data_copy, treated_regions, treatment_times = drop_unused_treated_regions(
            data_copy, treated_regions, treatment_times, period_dates, time_to_index, notyet,
            hint=start_date_hint(start_date, all_times, period_dates, message_date))
    if has_treated_regions and len(set(treatment_times)) == 1:
        data_copy, treated_regions, treatment_times = drop_treated_regions_without_window(data_copy, treated_regions, treatment_times)
        if needs_treated_regions and not treated_regions:
            raise DiDIntError("None of the treated regions is observed both before and from its treatment time.")

    # Under common adoption (every treated region first treated in the same period) didint()
    # estimates the ATT by one regression on region and period effects, in which every
    # pre-treatment period is part of the base. The changes since the period before treatment
    # ("conditional2" and "integrated2") are then not the differences behind its estimate,
    # and they are not prepared.
    if has_treated_regions and len(set(treatment_times)) == 1:
        for kind in ("conditional2", "integrated2"):
            if kind not in plot_types:
                continue
            if not all_types:
                raise DiDIntError(f"plot_type = \"{kind}\" is not available under common adoption (every treated region treated at the "
                                  "same time): didint() then compares the periods from treatment on with all the pre-treatment "
                                  f"periods, not with the period before treatment. Use plot_type = \"{kind[:-1]}\" instead.")
            plot_types.remove(kind)

    # Regions as strings from here on (as are treated_regions)
    data_copy, treated_regions = validate_string_treated_regions(data_copy, treated_regions)

    # Convert categorical covariates into numeric dummy variable columns
    data_copy, covariates_to_include, covariates = process_covariates(covariates, data_copy, ref, factor)

    # The data as the first stage uses them: arrays sorted by region and period
    observations = build_observations(data_copy, covariates_to_include)

    # --------------------------------------------------------------------------------------
    # Step 3: First stage for each ccc option: lambda_{r,t}, the covariate-adjusted mean
    # outcome of each region and period (Karim & Webb 2026, eq. 45), estimated on all regions
    # as in didint()
    # --------------------------------------------------------------------------------------

    # The ccc options that the requested plot data use: the event study uses all of them, the
    # conditional data every option but "int", the integrated data "int"
    needs_conditional = wants("conditional") or wants("conditional2")
    needs_integrated = wants("integrated") or wants("integrated2")
    needed_ccc = [c for c in ccc if wants("event") or (needs_integrated if c == "int" else needs_conditional)]

    # The lambdas of every ccc option, one array per option with an entry per cell. The
    # cell-by-cell regressions of "int" are also kept, with their covariate slopes and covariate
    # means, for the integrated data.
    lambdas = {}
    int_fit = None
    for c in needed_ccc:
        lambda_df, _, covariate_fit = first_stage(observations, c, hc)
        # Under "add" the plotted lambdas can depend on the least-squares solution used
        if c == "add":
            warn_additive_identification(covariate_fit)
        if c == "int":
            int_fit = covariate_fit
        lambdas[c] = lambda_df["lambda"].to_numpy()

    # --------------------------------------------------------------------------------------
    # Step 4: Arrange the first-stage estimates into the table of each kind of plot data
    # --------------------------------------------------------------------------------------

    if date_format is None or date_format == "yyyy":
        date_format = assume_date_format(period)

    def date_label(date):
        return parse_date_to_string_didint(date, date_format)

    # The cells, with the number (from 0) and the label of every period, and the control
    # regions of a treated region in a period
    grid = PlotCells(observations.cells, time_to_index, date_label)
    treatment_periods = [time_to_index[date] for date in treatment_times]
    controls_of = control_regions_function(grid.cells.regions, treated_regions, treatment_periods, notyet) if has_treated_regions else None

    conditional_lambdas = {c: values for c, values in lambdas.items() if c != "int"}
    conditional = conditional2 = integrated = integrated2 = event = event_lambdas = pd.DataFrame()
    if wants("conditional"):
        conditional = conditional_trends_data(conditional_lambdas, grid)
    if wants("conditional2"):
        conditional2 = conditional_long_differences(conditional_lambdas, grid, treated_regions, treatment_periods, controls_of)
    if wants("integrated"):
        integrated = integrated_trends_data(lambdas["int"], int_fit, grid, treated_regions, treatment_periods, controls_of)
    if wants("integrated2"):
        integrated2 = integrated_long_differences(lambdas["int"], int_fit, grid, treated_regions, treatment_periods, controls_of)
    if wants("event"):
        event_lambdas = event_study_lambdas(lambdas, grid, treated_regions, treatment_periods)
        event = event_study_data(event_lambdas, weights, ci, hc)

    # --------------------------------------------------------------------------------------
    # Step 5: Return the tables as a DiDIntPlot, with what its plots need to know
    # --------------------------------------------------------------------------------------

    # Treatment times and periods: those of the treated regions when the regions are known,
    # otherwise the distinct ones in order
    if not has_treated_regions:
        first = {period_number: date for period_number, date in reversed(list(zip(treatment_periods, treatment_times)))}
        treatment_periods = sorted(first)
        treatment_times = [first[period_number] for period_number in treatment_periods]
    first_date, last_date = date_range(data_copy)
    specs = {"outcome": str(outcome), "plot_types": [kind for kind in PLOT_TYPES if wants(kind)], "ccc": needed_ccc,
             "covariates": [str(cov) for cov in covariates],
             "treated_regions": list(treated_regions) if has_treated_regions else [],
             "treatment_times": [date_label(date) for date in treatment_times],
             "treatment_periods": treatment_periods,
             "period_labels": [date_label(date) for date in period_dates],
             "notyet": notyet, "weights": weights, "ci": float(ci), "hc": hc,
             "period": str(period), "start_date": date_label(first_date), "end_date": date_label(last_date)}
    return DiDIntPlot(conditional, conditional2, integrated, integrated2, event, event_lambdas, make_specs(specs))


def normalized_options(options):

    # One option or several as a list of lower-case strings without blanks
    return ["".join(str(option).lower().split()) for option in as_list(options)]


def requested_plot_types(plot_type):

    # The kinds of plot data asked for with the `plot_type` argument, and whether that was "all"
    kinds = list(dict.fromkeys(normalized_options(plot_type)))
    if kinds == ["all"]:
        return list(PLOT_TYPES), True
    for kind in kinds:
        if kind not in PLOT_TYPES:
            raise DiDIntError(f"\"{kind}\" is not a valid 'plot_type'. Try \"all\" or any combination of: {join(PLOT_TYPES)}")
    return [kind for kind in PLOT_TYPES if kind in kinds], False


###########################################################################################
# Section 2: Parallel trends data (conditional and integrated)                            #
###########################################################################################

class PlotCells:

    # The region-period cells of the first stage, with what the tables of plot data show about
    # their periods: the number of every period on the period grid, counted from 0 (`periods`,
    # in the order of the cells' periods), and the label of its date (`labels`)

    def __init__(self, cells, time_to_index, date_label):
        self.cells = cells
        self.periods = np.array([time_to_index[date] for date in cells.periods])
        self.labels = np.array([date_label(date) for date in cells.periods], dtype=object)
        self.column = {period: t for t, period in enumerate(self.periods.tolist())}

    def numbers(self, regions, period):

        # The numbers of the cells of `regions` in a period, -1 without data
        # (a treated region can be left without data by `start_date` and `end_date`)
        if period not in self.column:
            return np.full(len(regions), -1)
        rows = np.array([self.cells.region_row.get(r, -1) for r in regions], dtype=int)
        return np.where(rows < 0, -1, self.cells.position[rows, self.column[period]])


def control_regions_function(regions, treated_regions, treatment_periods, notyet):

    # The control regions of a treated region r in a period, as a function of r and the number t
    # of the period: the never-treated regions and, with `notyet`, the regions of later cohorts
    # that are not yet treated in t. From the treatment of r on these are the controls of
    # didint(); before it, they are the regions that are untreated both in t and in the periods
    # around the treatment of r. Treated regions that are not among `regions` are left out.
    treatment_period = dict(zip(treated_regions, treatment_periods))
    never_treated = sorted((r for r in regions if r not in treatment_period), key=custom_sort_order)
    later = sorted((r for r in regions if r in treatment_period), key=custom_sort_order)

    def controls_of(r, t):
        if not notyet:
            return never_treated
        return never_treated + [j for j in later if treatment_period[j] > max(t, treatment_period[r])]

    return controls_of


def plot_data_table(columns):

    # A table of plot data from its columns: strings, whole numbers and floats
    integers = ("period", "n", "base_period", "treat_period", "time_since_treatment", "ngroup")
    floats = ("lambda", "delta", "y")
    table = {}
    for name, values in columns.items():
        if name in integers:
            table[name] = np.asarray(values, dtype=np.int64)
        elif name in floats:
            table[name] = np.asarray(values, dtype=float)
        else:
            table[name] = pd.Series(list(values), dtype=object).astype("str")
    return pd.DataFrame(table)


def conditional_trends_data(lambdas, grid):

    # The conditional parallel trends data: the lambda of every region and period under every
    # ccc option other than "int" (Karim & Webb 2026, eq. 45), with the number of observations
    # of the region in that period and the period number (from 0)
    cells = grid.cells
    n_options = len(lambdas)
    return plot_data_table({
        "region": np.tile(np.array(cells.regions, dtype=object)[cells.region], n_options),
        "time": np.tile(grid.labels[cells.period], n_options), "period": np.tile(grid.periods[cells.period], n_options),
        "ccc": np.repeat(np.array(list(lambdas), dtype=object), len(cells)),
        "lambda": np.concatenate(list(lambdas.values())), "n": np.tile(cells.n, n_options)})


class Changes:

    # Collects the changes in the outcome of a treated region and of its controls from one
    # period to another, for the tables "conditional2", "integrated" and "integrated2"

    def __init__(self, grid):
        self.grid = grid
        self.parts = []

    def add(self, predicted, regions, t, base, **keys):

        # The changes between the periods `base` and t of the `regions` that are observed in
        # both, where predicted(cells) gives the values of cells by their numbers. `keys` are the
        # values of the other columns.
        cells_t, cells_base = self.grid.numbers(regions, t), self.grid.numbers(regions, base)
        both = (cells_t >= 0) & (cells_base >= 0)
        cells_t, cells_base = cells_t[both], cells_base[both]
        n = self.grid.cells.n
        self.parts.append({"region": [r for r, observed in zip(regions, both) if observed], "period": t,
                           "time": self.grid.labels[self.grid.column[t]], "delta": predicted(cells_t) - predicted(cells_base),
                           "n": n[cells_t] + n[cells_base], **keys})

    def table(self, columns):
        sizes = [len(part["region"]) for part in self.parts]
        table = {}
        for name in columns:
            if name in ("region", "delta", "n"):
                table[name] = np.concatenate([np.asarray(part[name]) for part in self.parts]) if self.parts else []
            else:
                table[name] = np.repeat(np.array([part[name] for part in self.parts], dtype=object), sizes)
        return plot_data_table(table)


def conditional_long_differences(lambdas, grid, treated_regions, treatment_periods, controls_of):

    # The long differences of didint() under the ccc options other than "int" (the difference of
    # a region's lambda between a period and the period before treatment), for every period
    # instead of the treated periods only. For every ccc option and treated region r, with g - 1
    # the period before its treatment, and every other period t:
    #   delta_{j,t} = lambda_{j,t} - lambda_{j,g-1}
    # for j = r and for each control region j of r in t. For t at or after the treatment of r
    # these are the differences behind ATT(r,t); for earlier t they are the same comparison
    # where no effect is expected.
    # Returns one row per (ccc option, treated region, region, period) for which the region and
    # the treated region are observed in both periods, with n = n_{j,t} + n_{j,g-1} (the weight
    # of a control's long difference in didint()).
    changes = Changes(grid)
    treatment_period = dict(zip(treated_regions, treatment_periods))
    for option, values in lambdas.items():
        for r in sorted(treated_regions, key=custom_sort_order):
            g = treatment_period[r]
            base = g - 1
            if grid.numbers([r], base)[0] < 0:
                continue
            for t in grid.periods.tolist():
                if t == base or grid.numbers([r], t)[0] < 0:
                    continue
                changes.add(values.__getitem__, [r, *controls_of(r, t)], t, base, ccc=option, treated_region=r, base_period=base,
                            treat_period=g)
    return changes.table(["region", "time", "period", "ccc", "delta", "n", "treated_region", "base_period", "treat_period"])


def predicted_at(lambdas, fit, x):

    # The predicted outcome lambda_{j,t} + gamma_{j,t}' x of cells, given by their numbers, at the
    # covariate values x
    return lambda cells: lambdas[cells] + fit.slopes[cells] @ x


def integrated_trends_data(lambdas, fit, grid, treated_regions, treatment_periods, controls_of):

    # The data of the integrated parallel trends plot of Karim & Webb (2026, eqs. 36-38).
    # `lambdas` and `fit` hold the intercept lambda_{j,t}, the covariate slopes gamma_{j,t} and
    # the covariate means xbar_{j,t} from the regression of the outcome on the covariates in
    # every region-period cell (eq. 36; the first stage under ccc = "int").
    # For every treated region r and every period t that has a preceding period t-1, the change
    # in the predicted outcome of region j, evaluated at the covariate means of r in period t, is
    #   delta_{j -> r,t} = (lambda_{j,t} + gamma_{j,t}' xbar_{r,t}) - (lambda_{j,t-1} + gamma_{j,t-1}' xbar_{r,t})
    # for j = r (eq. 37) and for each control region j of r in t (eq. 38). These are the
    # integrated long differences of didint() under ccc = "int" (eqs. 46-47), taken from one
    # period to the next instead of from the period before treatment.
    # Returns one row per (treated region, region, period) for which both cells of the region and
    # the cell (r,t) of the treated region are observed, with n = n_{j,t} + n_{j,t-1}, the
    # observations behind the change.
    changes = Changes(grid)
    treatment_period = dict(zip(treated_regions, treatment_periods))
    for r in sorted(treated_regions, key=custom_sort_order):
        for t in grid.periods.tolist():
            own = grid.numbers([r], t)[0]
            if t == 0 or own < 0:
                continue
            changes.add(predicted_at(lambdas, fit, fit.xbar[own]), [r, *controls_of(r, t)], t, t - 1, treated_region_covars=r,
                        treat_period=treatment_period[r])
    return changes.table(["region", "time", "period", "delta", "n", "treated_region_covars", "treat_period"])


def integrated_long_differences(lambdas, fit, grid, treated_regions, treatment_periods, controls_of):

    # The integrated long differences of didint() under ccc = "int" (Karim & Webb 2026, eqs.
    # 46-47), for every period instead of the treated periods only. For every treated region r,
    # with g - 1 the period before its treatment, and every other period t:
    #   delta_{j -> r,t} = (lambda_{j,t} + gamma_{j,t}' xbar_{r,t}) - (lambda_{j,g-1} + gamma_{j,g-1}' xbar_{r,t})
    # for j = r and for each control region j of r in t. For t at or after the treatment of r
    # these are the long differences behind ATT(r,t); for earlier t they are the same
    # comparison where no effect is expected.
    # Returns one row per (treated region, region, period) for which the region is observed in
    # both periods and the cell (r,t) of the treated region is observed, with
    # n = n_{j,t} + n_{j,g-1} (the weight of a control's long difference in didint()).
    changes = Changes(grid)
    treatment_period = dict(zip(treated_regions, treatment_periods))
    for r in sorted(treated_regions, key=custom_sort_order):
        g = treatment_period[r]
        base = g - 1
        if grid.numbers([r], base)[0] < 0:
            continue
        for t in grid.periods.tolist():
            own = grid.numbers([r], t)[0]
            if t == base or own < 0:
                continue
            changes.add(predicted_at(lambdas, fit, fit.xbar[own]), [r, *controls_of(r, t)], t, base, treated_region_covars=r,
                        base_period=base, treat_period=g)
    return changes.table(["region", "time", "period", "delta", "n", "treated_region_covars", "base_period", "treat_period"])


###########################################################################################
# Section 3: Event study data                                                             #
###########################################################################################

def event_study_lambdas(lambdas, grid, treated_regions, treatment_periods):

    # The lambda of every treated region and period under every ccc option, with the period
    # relative to the region's treatment (`time_since_treatment`) and the number of observations
    # of the region in that period (`n`). The event study averages these.
    cells = grid.cells
    treatment_period = dict(zip(treated_regions, treatment_periods))
    regions = np.array(cells.regions, dtype=object)[cells.region]
    treated = np.array([r in treatment_period for r in cells.regions])[cells.region]
    regions = regions[treated]
    since = grid.periods[cells.period[treated]] - np.array([treatment_period[r] for r in regions], dtype=int)
    n_options = len(lambdas)
    return plot_data_table({"ccc": np.repeat(np.array(list(lambdas), dtype=object), len(regions)), "region": np.tile(regions, n_options),
                            "time_since_treatment": np.tile(since, n_options),
                            "lambda": np.concatenate([values[treated] for values in lambdas.values()]),
                            "n": np.tile(cells.n[treated], n_options)})


def t_quantile(df, p):

    # The p-quantile of the t-distribution. Older versions of SciPy only compute it to nine
    # digits, which one step of Newton's method on the distribution function corrects.
    t = stdtrit(df, p)
    density = np.exp(gammaln((df + 1) / 2) - gammaln(df / 2)) / np.sqrt(df * np.pi) * (1 + t**2 / df) ** (-(df + 1) / 2)
    return t - (stdtr(df, t) - p) / density if density > 0 else t


def event_study_data(event_lambdas, weights, ci, hc):

    # For each ccc option and each period relative to treatment: the mean of the treated
    # regions' lambdas (`y`), with its HC standard error and confidence interval from the
    # regression of those lambdas on a constant, and the number of regions behind it (`ngroup`).
    # With `weights`, a region is weighted by its share of the observations of the regions
    # observed at the same period relative to treatment; otherwise the regions count equally.
    # Rows are sorted by ccc option and period.
    columns = {name: [] for name in ("ccc", "time_since_treatment", "y", "se", "ci_lower", "ci_upper", "ngroup")}
    for (option, since), group in event_lambdas.groupby(["ccc", "time_since_treatment"], sort=True):
        ngroup = len(group)
        lambdas, n = group["lambda"].to_numpy(), group["n"].to_numpy()
        weight = n / n.sum() if weights else np.full(ngroup, 1 / ngroup)
        y = np.sum(weight * lambdas)
        se = ci_lower = ci_upper = missing

        # Weighted least squares on a constant, as least squares on rows scaled by the square
        # root of their weights; a standard error needs at least two regions
        if ngroup >= 2:
            X = np.sqrt(weight)[:, None]
            Y = lambdas * np.sqrt(weight)
            beta_hat = safe_solve(X, Y)
            if not ismissing(beta_hat):
                resid = Y - X @ beta_hat
                se = np.sqrt(compute_hc_covariance(X, resid, hc)[0, 0])
                t_crit = t_quantile(ngroup - 1, 1 - ((1 - ci) / 2))
                ci_lower = beta_hat[0] - t_crit * se
                ci_upper = beta_hat[0] + t_crit * se
        for name, value in zip(columns, (option, since, y, se, ci_lower, ci_upper, ngroup)):
            columns[name].append(value)
    table = plot_data_table({name: values for name, values in columns.items() if name not in ("se", "ci_lower", "ci_upper")})
    for position, name in enumerate(("se", "ci_lower", "ci_upper"), start=3):
        table.insert(position, name, float_column(columns[name]))
    return table
