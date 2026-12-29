###########################################################################################
# estimate_didint.py: the DID-INT estimator                                               #
#                                                                                         #
#   Section 1: didint(), the main function                                                #
#   Section 2: Long differences                                                           #
#   Section 3: ATT(r,t), sub-aggregates and the aggregate ATT                             #
#   Section 4: Regressions and edge-case standard errors                                  #
#   Section 5: Jackknife                                                                  #
#   Section 6: Randomization inference                                                    #
#                                                                                         #
# The first stage is in common_computation.py, the argument and data checks are in        #
# data_checks.py and date_helpers.py, and the engine that recomputes the estimates for    #
# the jackknife and the randomization inference is in batched_engine.py. The second       #
# stage under common adoption, a single regression, is in common_adoption.py.             #
#                                                                                         #
# Papers referred to in the comments:                                                     #
#   Karim & Webb (2026), "Good Controls Gone Bad: Difference-in-Differences with          #
#       Covariates" (the DID-INT paper; equation numbers are from this paper)             #
#   Karim, Webb, Austin & Strumpf (2026), "Difference-in-Differences with Unpoolable      #
#       Data" (the UN-DID paper)                                                          #
#   Austin, Strumpf, Karim & Webb (2026), "Which Policy Works, and Where?"                #
#   Callaway & Sant'Anna (2021), "Difference-in-Differences with multiple time periods"   #
#   MacKinnon & Webb (2020), "Randomization inference for difference-in-differences       #
#       with few treated clusters"                                                        #
#   Racine & MacKinnon (2007), "Inference via kernel smoothing of bootstrap P values"     #
#   MacKinnon, Nielsen & Webb (2023), "Cluster-robust inference: A guide to empirical     #
#       practice" and "Fast and reliable jackknife and bootstrap methods for              #
#       cluster-robust inference"                                                         #
###########################################################################################

import random
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.special import ndtr, stdtr

from . import batched_engine as engine
from . import common_adoption as common
from ._messages import DiDIntError, join, warn
from .common_computation import (
    IDENTIFICATION_RTOL,
    build_observations,
    compute_hc_covariance,
    first_stage,
    ismissing,
    missing,
    safe_solve,
)
from .data_checks import (
    DEFAULT_POLICY,
    as_list,
    check_date_format,
    check_missing_vals,
    check_option,
    check_positive_integer,
    check_ri_kernel_cutoff,
    check_treated_regions,
    clean_region_column,
    clean_region_names,
    data_type_check,
    distinct_values,
    drop_treated_regions_without_window,
    drop_unused_treated_regions,
    gvar_or_treatment_times,
    hc_checks,
    policy_assignments,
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
from .results import build_result

###########################################################################################
# Section 1: didint(), the main function                                                  #
###########################################################################################

def didint(outcome, region, time, data, *,
           gvar=None, treated_regions=None, treatment_times=None, pvar=None, treated_policies=None,
           date_format=None, covariates=None, ccc="int", agg="cohort", weighting="both",
           combine_policies=False, policy_weighting="equal", factor=None, ref=None,
           freq=None, freq_multiplier=1, start_date=None, end_date=None,
           nperm=999, ri_kernel_cutoff=99, seed=None,
           use_pre_controls=False, notyet=None, hc="hc1", truejack=False, edgecase=False):
    """Estimate the average effect of treatment on the treated (ATT) by integrated difference-in-differences.

    The covariate effects may vary by region, by time, or by both region and time simultaneously.

    Under staggered adoption (treated regions with different treatment times) the estimator of Karim & Webb
    (2026) is computed in five steps:

    1. First stage: a covariate-adjusted mean of the outcome, lambda(r,t), is estimated for every region r and
       period t, with the covariate effects restricted as the `ccc` argument specifies.
    2. Long differences: for every region, the change in lambda between a period t and the period just before a
       cohort's treatment time.
    3. ATT(r,t): for each treated region r and each period t from its treatment time on, its long difference
       minus the weighted mean of the long differences of its controls: the never-treated regions and, with
       ``notyet=True``, the regions not yet treated at t.
    4. Sub-aggregate ATTs: weighted means of the ATT(r,t)'s within the groups of the chosen `agg`.
    5. Aggregate ATT: the weighted mean of the sub-aggregate ATTs.

    With ``combine_policies=True``, an optional sixth step pools the ATTs of different policies.

    Under common adoption (every treated region treated at the same time) the first stage is the same and Steps 2
    to 5 are replaced by one regression, as in Karim, Webb, Austin & Strumpf (2026, Section 5.1): the first-stage
    estimates of every region and period are regressed on region effects, period effects and the treatment
    indicator, and the coefficient of the treatment indicator is the ATT. It compares the periods from treatment
    on with all the pre-treatment periods, instead of with the period just before treatment. Under ``ccc="int"``
    with covariates the regression uses each cell's fitted outcome at covariate means of the treated regions,
    which keeps the integration of Karim & Webb (2026). There are no ATT(r,t)'s and no sub-aggregate ATTs: the
    result is the aggregate ATT or, with a policy aggregation, the ATT of each policy, from one such regression
    per policy on that policy's treated regions and the controls.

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
        The treated region(s), of the type of the column named by `region`.
    treatment_times : list of str, int or date, or a single one, optional
        The treatment times of the `treated_regions`, in the same order: the first treatment time is that of the
        first treated region, and so on. A single treatment time applies to every treated region.
    pvar : str, optional
        Name of the column with the policy that each region adopts (constant within a region; missing, 0,
        ``"0"`` or ``""`` for never-treated regions). Use either `pvar` or `treated_policies`.
    treated_policies : list of str or numbers, or a single one, optional
        The policies of the `treated_regions`, in the same order. It cannot be combined with `gvar` (use `pvar`
        instead). If neither `pvar` nor `treated_policies` is given, every treated region has the same policy.
        Policies only matter for the policy aggregations: controls are never-treated regions (and, with
        `notyet`, not-yet-treated regions) whatever their policy.
    date_format : str, optional
        Date format (for example ``"yyyy"`` or ``"yyyy-mm-dd"``) with which the dates given as strings are read:
        those of the time column, `start_date`, `end_date` and `treatment_times`.
    covariates : list of str, or a single one, optional
        Names of the covariates. Text and categorical columns become dummy variables (see `ref`). The order of
        the covariates matters when covariates are collinear: under `ccc` ``"hom"``, ``"region"``, ``"time"`` and
        ``"int"``, a covariate that is a linear combination of covariates listed before it is dropped wherever the
        covariate slopes are estimated (in all the data, in each region, in each period, or in each region-period
        cell). A warning names the dropped covariates under ``"hom"``, ``"region"`` and ``"time"``, and under
        ``"int"`` the ATT(r,t)'s that depend on a dropped covariate.
    ccc : {"int", "hom", "time", "region", "add"}, default "int"
        Which version of DID-INT is used: how the covariate effects may vary. ``"hom"``: not at all; ``"time"``:
        by period; ``"region"``: by region; ``"add"``: by region and by period, additively; ``"int"``: freely by
        region and period.
        The long differences are the integrated ones of Karim & Webb (2026, eqs. 46-47): the change in a region's
        covariate slopes is evaluated at the treated region's covariate means. That covariate term cancels in
        every ATT(r,t) except under ``"int"``, so only ``"int"`` estimates with covariates depend on it.
    agg : str, default "cohort"
        The aggregation method. Each option groups the ATT(r,t)'s differently: ``"cohort"`` (by treatment time),
        ``"simple"`` (by treatment time and period), ``"region"`` (by treated region), ``"rgt"`` (no grouping: one
        ATT per treated region and period), ``"time"`` (by periods since treatment), ``"calendar"`` (by period),
        and the policy aggregations ``"policy"``, ``"policy_gt"``, ``"policy_cohort"``, ``"policy_calendar"`` and
        ``"policy_time"``.
        Every sub-aggregate is a weighted mean of ATT(r,t) estimates, and ``agg_att`` is a weighted mean of the
        sub-aggregates, so ``agg_att`` can differ across `agg` options (it does not under `weighting` ``"att"`` or
        ``"both"``).
        The policy aggregations form the same sub-aggregates within each policy (``"policy"`` has one per policy)
        and report each policy's ATT in ``att_p``, on the first row of that policy, instead of ``agg_att``.
        Unlike the group effects of Callaway & Sant'Anna (2021), which weight a cohort's post-treatment periods
        equally, ``"cohort"`` weights them as `weighting` specifies.
        Under common adoption there are no sub-aggregates and `agg` only decides whether one ATT is estimated
        (every option that is not a policy aggregation) or one per policy (every policy aggregation).
    weighting : {"both", "att", "diff", "none"}, default "both"
        Which of the three averages behind an estimate are weighted by numbers of observations: the controls' long
        differences within each ATT(r,t) (first), the ATT(r,t)'s within each sub-aggregate ATT (second), and the
        sub-aggregate ATTs within the aggregate ATT (third). ``"diff"`` weights the first, ``"att"`` the second and
        third, ``"both"`` all three, and ``"none"`` none.
        Under common adoption there is one regression instead of three averages: ``"none"`` weights its
        region-period cells equally, and every other option weights them by their numbers of observations.
    combine_policies : bool, default False
        With a policy aggregation, also report the pooled estimate across policies, ``att_pool``, the
        `policy_weighting`-weighted mean of the policies' ATTs, with its own inference columns. Its HC standard
        error has (number of policies - 1) degrees of freedom, so two policies give one degree of freedom.
        ``att_pool`` is the overall ATT across policies for the policy aggregations (they have no ``agg_att``).
        With a non-policy aggregation there is nothing to pool and the argument is ignored.
    policy_weighting : {"equal", "treated_obs", "treated_cells", "treated_regions"}, default "equal"
        Weight of each policy in ``att_pool``: ``"equal"`` (the typical policy), ``"treated_obs"`` (the policy's
        treated observations), ``"treated_cells"`` (its number of treated region-periods) or
        ``"treated_regions"`` (its number of treated regions). Only used with ``combine_policies=True``.
    factor : list of str, or a single one, optional
        The covariates that are categorical although their categories are coded as numbers, for example
        ``factor="education"``. Text and pandas categorical columns are always categorical. A categorical covariate
        becomes one dummy variable for every category but one.
    ref : dict, optional
        For categorical covariates, the category to use as the reference (baseline) category, as
        ``{covariate: category}``. By default the first category in sorted order, or in the order of a pandas
        categorical column.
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
    nperm : int, default 999
        The number of unique permutations (not including the initial assignment of treatment times) to be
        considered in the randomization inference. If no more than `nperm` unique permutations exist, all of them
        are used.
    ri_kernel_cutoff : int, None or False, default 99
        When the randomization inference uses fewer than `ri_kernel_cutoff` permutations (because `nperm` is that
        small, or because no more unique permutations exist), its p-values are kernel-smoothed (Racine & MacKinnon
        2007) instead of counting the placebo estimates at least as large as the observed one. Set it to None,
        False or 0 to never smooth.
    seed : int, optional
        The seed of the randomization inference procedure, a positive integer. The same seed gives the same
        permutations, as long as the regions are in the same order. Python's and NumPy's global random number
        generators are neither used nor changed; without `seed` one is drawn from the operating system, and
        reported in ``specs.seed``.
    use_pre_controls : bool, default False
        An alias of `notyet`.
    notyet : bool, optional
        Whether pre-treatment periods from treated regions are used as controls. It has no effect under common
        adoption, where no region is treated later than another.
    hc : {"hc0", "hc1", "hc2", "hc3", "hc4"} or 0 to 4, default "hc1"
        The heteroskedasticity-consistent covariance matrix estimator (HCCME).
        An ATT(r,t) is estimated from one treated region and its controls, and the treated region's leverage is 1,
        so its HC2, HC3 and HC4 standard errors are NaN. The HC standard error of a sub-aggregate or aggregate
        comes from the spread of the estimates it averages and treats them as independent; estimates that share
        control regions are not, so it can be too small. The jackknife and the randomization inference do not
        rely on that independence.
        Under common adoption the HC standard error is that of the treatment indicator's coefficient in the
        regression on region and period effects, which has one observation per region-period cell.
    truejack : bool, default False
        Whether the jackknife re-estimates the first stage without the deleted region. Under `ccc` ``"add"``,
        ``"time"`` and ``"hom"`` the covariate effects depend on values from all regions, so dropping a region
        changes the lambdas, and valid jackknife standard errors need ``truejack=True``. Under ``"int"`` and
        ``"region"`` it makes no difference.
    edgecase : bool, default False
        When an ATT(r,t) has at least two control regions, its standard error can be calculated from the
        regression of the long differences on a constant and the treatment indicator. With only one control region
        it can still be constructed from the variances and covariances of the relevant means, which takes more
        computation and is done with ``edgecase=True``.
        Under ``ccc="int"`` with covariates the ATT also depends on the treated region's covariate means, and the
        `edgecase` standard error is conditional on the observed covariates: it treats those means as fixed. Every
        `edgecase` standard error assumes that observations in different region-period cells are independent, as in
        repeated cross-sections. With panel data, where the same individuals are observed in several periods, it
        omits the covariances between a region's periods, and the `edgecase` standard errors are then generally
        biased. Not available for ``ccc="add"``.
        Under common adoption the regression lacks residual degrees of freedom only with one treated region, one
        control region, one period before treatment and one from treatment on; `edgecase` gives the standard error
        in that case and changes nothing otherwise.

    Returns
    -------
    DiDIntResult
        Printing it shows a summary of the specification, the aggregate ATT and the sub-aggregate ATTs. Its
        fields hold the results as DataFrames:

        - ``agg``: the aggregate ATT (for the policy aggregations, the ATT of each policy and, with
          ``combine_policies=True``, the pooled ATT).
        - ``sub``: the sub-aggregate ATTs of the chosen `agg`, with the weight of each in the aggregate ATT
          (missing when they are weighted equally and for ``agg="policy"``).
        - ``att_rt``: the ATT of each treated region in each period from its treatment time on.
        - ``specs``: the specification that was estimated, including the period length, the date range and the
          number of permutations used.
        - ``table``: every result in one wide table (``result.to_dataframe()`` returns a copy).

        In ``agg`` and ``sub`` the estimates are in the column ``att``, with ``se`` and ``pval`` (HC standard error
        and p-value), ``jknife_se`` and ``jknife_pval`` (jackknife) and ``ri_pval`` (randomization inference).

    Raises
    ------
    DiDIntError
        A `ValueError`: an argument or the data cannot be used.

    Notes
    -----
    The wide table has one row per sub-aggregate ATT:

    - The columns identifying the sub-aggregate: ``treatment_time`` (``"cohort"``), ``g1``, ``time`` and ``gvar``
      (``"simple"``: the period before treatment, the period, and the treatment time), ``region`` (``"region"``),
      ``region``, ``gvar`` and ``t`` (``"rgt"``), ``periods_post_treat`` (``"time"``), ``t`` (``"calendar"``). The
      policy aggregations add a ``policy`` column.
    - The sub-aggregate ATT, in ``att_cohort``, ``att_gt``, ``att_r``, ``att_rgt``, ``att_t``, ``att_calendar`` or
      ``att_p``, and its inference in the columns with the same name prefixed by ``se_`` and ``pval_`` (HC standard
      error and p-value), ``jknifese_`` and ``jknifepval_`` (jackknife) and ``ri_pval_`` (randomization inference).
    - The aggregate ATT, ``agg_att``, with ``se_agg_att``, ``pval_agg_att``, ``jknifese_agg_att``,
      ``jknifepval_agg_att`` and ``ri_pval_agg_att``, on the first row. For the policy aggregations each policy's
      ATT is in ``att_p`` (with the same prefixes) on the first row of that policy and, with
      ``combine_policies=True``, the pooled ATT is in ``att_pool`` (with the same prefixes) on the first row and
      each policy's weight in it is in ``policy_weights``.
    - ``nperm``: the number of permutations used in the randomization inference (first row).
    - ``weights``: the weight of each sub-aggregate in the aggregate ATT (for the policy aggregations, in its
      policy's ATT). It is missing when the sub-aggregates are weighted equally, under `weighting` ``"none"`` or
      ``"diff"``, and for ``agg="policy"``.
    - ``adoption``: ``"common"`` if every treated region has the same treatment time, otherwise ``"staggered"``.
    - ``period``, ``start_date`` and ``end_date``: the period length and the date range of the data used.

    A jackknife needs at least two treated and two control regions, overall and for each estimate, and the
    sub-aggregates of ``"region"`` and ``"rgt"``, which each have a single treated region, never have jackknife
    standard errors.

    Estimates that are not available are missing (``pandas.NA``). That is kept apart from NaN, the result of a
    calculation that is undefined, such as the HC3 standard error of an ATT(r,t). Columns with estimates have the
    pandas dtype ``Float64``; ``column.to_numpy(dtype=float, na_value=float("nan"))`` turns one into an ordinary
    array.

    Under common adoption ``specs.adoption`` is ``"common"``, ``att_rt`` is empty, and ``sub`` is empty unless a
    policy aggregation is used. The wide table then has a single row with ``agg_att``, its inference columns,
    ``nperm``, ``adoption``, ``period``, ``start_date`` and ``end_date``; with a policy aggregation it has the
    columns of ``agg="policy"``, one row per policy.

    References
    ----------
    - Karim & Webb (2026). "Good Controls Gone Bad: Difference-in-Differences with Covariates".
      https://arxiv.org/abs/2412.14447
    - Karim, Webb, Austin & Strumpf (2026). "Difference-in-Differences with Unpoolable Data".
      https://arxiv.org/abs/2403.15910
    - MacKinnon & Webb (2020). "Randomization inference for difference-in-differences with few treated clusters".
      https://doi.org/10.1016/j.jeconom.2020.04.024
    - Racine & MacKinnon (2007). "Inference via kernel smoothing of bootstrap P values".
      https://doi.org/10.1016/j.csda.2006.11.013
    - Callaway & Sant'Anna (2021). "Difference-in-Differences with multiple time periods".
      https://doi.org/10.1016/j.jeconom.2020.12.001

    Examples
    --------
    >>> import pandas as pd
    >>> from didintpy import didint
    >>> data = pd.read_csv("merit.csv", dtype={"state": str})
    >>> result = didint("coll", "state", "year", data,
    ...                 treated_regions=["34", "57", "58", "59", "61", "64", "71", "72", "85", "88"],
    ...                 treatment_times=[2000, 1998, 1993, 1997, 1999, 1996, 1991, 1998, 1997, 2000],
    ...                 covariates=["male", "asian", "black"], ccc="region", seed=1234)
    >>> print(result)            # a summary
    >>> result.sub               # the ATT of each cohort
    """

    # --------------------------------------------------------------------------------------
    # Step 1: Check the arguments
    # --------------------------------------------------------------------------------------

    hc = hc_checks(hc)
    data_type_check(data)
    date_format = check_date_format(date_format)
    freq_multiplier = check_positive_integer(freq_multiplier, "freq_multiplier")
    if freq is None and freq_multiplier != 1:
        warn("'freq_multiplier' is only used together with 'freq'. It is ignored.")

    # Let notyet override use_pre_controls
    use_pre_controls = bool(use_pre_controls if notyet is None else notyet)
    covariates, factor = as_list(covariates), as_list(factor)
    covariates = None if covariates is None else list(dict.fromkeys(covariates))

    # Region names without spaces around them
    treated_regions = clean_region_names(treated_regions)
    data = clean_region_column(data, region)

    # Treated regions and their treatment times, from gvar or from treated_regions and treatment_times
    treated_regions, treatment_times = gvar_or_treatment_times(gvar, treatment_times, treated_regions, data, region)

    # Policy of each treated region, from pvar or treated_policies
    region_policies = policy_assignments(pvar, treated_policies, treated_regions, gvar, data, region)

    start_date = start_end_date_checks(start_date, "start_date", date_format)
    end_date = start_end_date_checks(end_date, "end_date", date_format)

    ccc = check_option(ccc, "ccc", ["hom", "time", "region", "add", "int"])
    # The default seed comes from the operating system, so that Python's and NumPy's global
    # random number generators are left as they were
    seed = random.SystemRandom().randint(1, 1000000) if seed is None else check_positive_integer(seed, "seed")
    nperm = check_positive_integer(nperm, "nperm")
    ri_kernel_cutoff = check_ri_kernel_cutoff(ri_kernel_cutoff)

    if str(agg).lower() == "none":
        raise DiDIntError("agg = \"none\" has been removed; every agg reports the aggregate ATT in agg_att. Use e.g. agg = \"simple\".")
    agg = check_option(agg, "agg", ["cohort", "region", "simple", "rgt", "time", "calendar",
                                    "policy", "policy_gt", "policy_cohort", "policy_calendar", "policy_time"])
    weighting = check_option(weighting, "weighting", ["both", "none", "att", "diff"])

    # Pooling across policies only exists for the policy aggregations; with any other agg,
    # combine_policies has nothing to pool and is ignored
    policy_weighting = check_option(policy_weighting, "policy_weighting", ["equal", "treated_obs", "treated_cells", "treated_regions"])
    if not combine_policies and policy_weighting != "equal":
        raise DiDIntError("'policy_weighting' only applies when 'combine_policies = True'.")
    combine_policies = bool(combine_policies) and is_policy_agg(agg)

    # --------------------------------------------------------------------------------------
    # Step 2: Clean the data and match its dates to periods
    # --------------------------------------------------------------------------------------

    # Work on a DataFrame that shares the columns of `data`; columns added here are not added to `data`
    data_copy = select_columns(data, outcome, region, time, covariates)

    # Check that the specified columns exist and can be processed
    data_copy, treatment_times = validate_data(data_copy, outcome, region, time, covariates, treatment_times, date_format,
                                               warn_missing_covariates=False)

    # Treated regions and treatment times as lists of the same length, each region listed once.
    # A single treatment time applies to every treated region.
    treated_regions, treatment_times = check_treated_regions(treated_regions, treatment_times)

    # Drop rows with missing values
    data_copy = check_missing_vals(data_copy, region, time, covariates)

    # The region column and treated_regions must both be numbers or both be strings
    validate_region_types(treated_regions, data_copy, region)
    data_copy = data_copy.assign(region_71X9yTx=data_copy[region])
    if data_copy["region_71X9yTx"].nunique() == 1:
        raise DiDIntError("Not enough non-missing observations: found only 1 region after dropping missing observations.")

    # Convert dates to dates and keep the data between start_date and end_date
    data_copy, treatment_times, start_date, end_date, all_times, freq = validate_and_convert_dates(
        data_copy, time, treatment_times, date_format, freq, start_date, end_date)

    # Leave out the treated regions that are not in the data, before their treatment times can
    # affect the periods
    treated_regions, treatment_times = validate_treated_regions(treated_regions, treatment_times, data_copy)

    # How dates are written in warnings and errors
    message_date = message_date_label(data_copy[time], date_format)

    # Build the period grid and match every date and treatment time to a period on it
    data_copy, treatment_times, treated_regions, match_to_these_dates, time_to_index, period = perform_date_matching(
        data_copy, all_times, freq, freq_multiplier, start_date, end_date, treatment_times, treated_regions, message_date)
    if not treated_regions:
        raise DiDIntError("None of the treated regions has a treatment time within the data used (after its first date and no later "
                          "than its last date).")

    # Added to the messages about ATTs that cannot be computed
    hint = start_date_hint(start_date, all_times, match_to_these_dates, message_date)

    # Make sure control regions exist (among them the regions treated after the last date).
    # Not-yet-treated regions can only serve as controls when there are at least two treatment times.
    if set(distinct_values(data_copy["region_71X9yTx"])) <= set(treated_regions):
        if not use_pre_controls:
            raise DiDIntError("No control regions were found.")
        if len(set(treatment_times)) == 1:
            raise DiDIntError("No valid control regions were found.")

    # Leave out the treated regions that enter no estimate, for example because they are not
    # observed before their treatment time
    if len(set(treatment_times)) > 1:
        data_copy, treated_regions, treatment_times = drop_unused_treated_regions(
            data_copy, treated_regions, treatment_times, match_to_these_dates, time_to_index, use_pre_controls, hint=hint)

    # Common adoption: every treated region is first treated in the same period. The second
    # stage is then a single regression that gives the aggregate ATT, or one per policy with a
    # policy aggregation; there are no sub-aggregates and no not-yet-treated regions.
    common_adoption = len(set(treatment_times)) == 1
    if common_adoption:
        data_copy, treated_regions, treatment_times = drop_treated_regions_without_window(data_copy, treated_regions, treatment_times)
        if not treated_regions:
            raise DiDIntError("None of the treated regions is observed both before and from its treatment time.")
        agg = "policy" if is_policy_agg(agg) else "none"
        use_pre_controls = False

    # Regions as strings from here on (as are treated_regions)
    data_copy, treated_regions = validate_string_treated_regions(data_copy, treated_regions)

    # Convert categorical covariates into numeric dummy variable columns
    data_copy, covariates_to_include, covariates = process_covariates(covariates, data_copy, ref, factor)

    # The data as the first stage uses them: arrays sorted by region and period
    observations = build_observations(data_copy, covariates_to_include)

    # The edgecase standard errors are not available for ccc = "add" (its first stage is rank deficient)
    if edgecase and ccc == "add":
        warn("'edgecase' standard errors are not available for the 'ccc = add' option.")
        edgecase = False

    # Under "int" and "region" deleting a region does not change the other regions' estimates, so
    # the jackknife never needs to re-estimate the first stage
    if ccc in ("int", "region"):
        truejack = False

    # --------------------------------------------------------------------------------------
    # Step 3: First stage. lambda_{r,t}, the covariate-adjusted mean outcome of each region
    # and period (Karim & Webb 2026, eq. 45)
    # --------------------------------------------------------------------------------------

    lambda_df, vcov_lambda, covariate_fit = first_stage(
        observations, ccc, hc, edgecase, time_to_index=time_to_index, treatment_times=treatment_times,
        match_to_these_dates=match_to_these_dates, treated_regions=treated_regions, use_pre_controls=use_pre_controls,
        common_adoption=common_adoption)

    # Policies of the treated regions. They only enter the policy aggregations: controls do not
    # depend on policy, so every other agg treats all treated regions as having one policy.
    policy = PolicyOptions({r: region_policies[r] if is_policy_agg(agg) else DEFAULT_POLICY for r in treated_regions},
                           combine_policies, policy_weighting)

    # Integrated long differences (Karim & Webb 2026, eqs. 46-47) add a covariate term to each
    # long difference. It cancels in ATT(r,t) for every ccc except "int": it is zero for "hom"
    # and "region", and for "time" and "add" the treated region and its controls carry the same
    # time slopes at the same covariate means. So it is only applied under "int" with covariates.
    integration = covariate_fit if ccc == "int" and covariates_to_include else None

    if common_adoption:

        # ----------------------------------------------------------------------------------
        # Steps 4 to 6 under common adoption: one regression of the first-stage estimates on
        # region effects, period effects and the treatment indicator gives the ATT (Karim, Webb,
        # Austin & Strumpf 2026, Section 5.1), with its HC standard error, its jackknife and its
        # randomization inference. There are no ATT(r,t)'s.
        # ----------------------------------------------------------------------------------

        results, randomize = common.common_adoption_second_stage(
            lambda_df, covariate_fit, vcov_lambda, observations, treatment_times[0], policy, is_policy_agg(agg), ccc,
            integration, weighting, hc, truejack, nperm, ri_kernel_cutoff, seed)
        att_rt = pd.DataFrame()

    else:

        # ----------------------------------------------------------------------------------
        # Step 4: Long differences of the lambdas
        # ----------------------------------------------------------------------------------

        # diff_df holds the long differences of the treated regions and of their controls;
        # ri_diff_df the extra ones that randomization inference needs
        diff_df, ri_diff_df = construct_diff_df(lambda_df, observations.cells, treated_regions, treatment_times, time_to_index,
                                                match_to_these_dates, use_pre_controls, hint=hint)

        # Randomization inference is only possible if every region has every long difference
        # and every treated region is observed in the period before its treatment
        has_base_period = all(observations.cells.row(r, match_to_these_dates[time_to_index[g] - 1]) >= 0
                              for r, g in zip(treated_regions, treatment_times))
        randomize = check_prior_to_ri(diff_df, ri_diff_df, has_base_period)

        # ----------------------------------------------------------------------------------
        # Step 5: ATT(r,t) for every treated region and post-treatment period (Karim & Webb 2026,
        # eq. 48), then the sub-aggregates of the chosen agg and the aggregate ATT, all weighted
        # means of ATT(r,t)'s (eq. 49)
        # ----------------------------------------------------------------------------------

        # Warn where the data leave an ATT(r,t) undetermined: under "int", the ATT(r,t)'s that
        # depend on covariates dropped from a cell's regression; under "add", rank deficiency
        # beyond the split of the slopes between regions and periods
        if integration is not None:
            warn_dropped_covariates_int(integration, diff_df, message_date)
        if ccc == "add":
            warn_additive_identification(covariate_fit, diff_df, weighting)

        att_rt = build_att_rt(diff_df, weighting, hc, vcov_lambda, integration=integration, policies=policy.labels)
        results = sub_aggregate_results(att_rt, agg, weighting, hc, pooled=policy.pooled)
        if is_policy_agg(agg):
            # Each policy's ATT and, with combine_policies, the pooled ATT across policies
            results = policy_att_results(results, att_rt, agg, weighting, hc, policy)
        else:
            results = aggregate_att(results, agg, weighting, hc)

        # ----------------------------------------------------------------------------------
        # Step 6: Jackknife and randomization inference. Both recompute the same weighted means,
        # on each deletion of a region and on each permutation of the treatment assignment.
        # ----------------------------------------------------------------------------------

        results = jackknife_procedure(results, att_rt, diff_df, agg, weighting, use_pre_controls, truejack, observations, ccc,
                                      treated_regions, treatment_times, time_to_index, match_to_these_dates,
                                      integration=integration, policy=policy)
        if randomize:
            results = randomization_inference(results, att_rt, pd.concat([diff_df, ri_diff_df], ignore_index=True), agg, weighting,
                                              use_pre_controls, treated_regions, treatment_times, nperm, ri_kernel_cutoff, seed,
                                              integration=integration, policy=policy)

    # --------------------------------------------------------------------------------------
    # Step 7: Add the adoption type, the period length and the date range to the results
    # --------------------------------------------------------------------------------------

    if date_format is None or date_format == "yyyy":
        date_format = assume_date_format(period)
    n_rows = len(results["nperm"])
    results["adoption"] = ["common" if common_adoption else "staggered"] * n_rows
    results["period"] = [str(period)] * n_rows
    first_date, last_date = date_range(data_copy)
    results["start_date"] = [parse_date_to_string_didint(first_date, date_format)] * n_rows
    results["end_date"] = [parse_date_to_string_didint(last_date, date_format)] * n_rows

    # --------------------------------------------------------------------------------------
    # Step 8: Arrange the table of results into a DiDIntResult (see results.py)
    # --------------------------------------------------------------------------------------

    specs = {"outcome": str(outcome), "covariates": [str(cov) for cov in covariates],
             "ccc": ccc, "agg": agg, "adoption": results["adoption"][0], "weighting": weighting,
             "notyet": use_pre_controls, "hc": hc, "truejack": bool(truejack), "edgecase": bool(edgecase),
             "combine_policies": combine_policies, "policy_weighting": policy_weighting,
             "nperm": int(results["nperm"][0]) if randomize else missing, "ri_kernel_cutoff": ri_kernel_cutoff, "seed": seed,
             "period": results["period"][0], "start_date": results["start_date"][0], "end_date": results["end_date"][0]}
    return build_result(results, att_rt, specs)


###########################################################################################
# Section 2: Long differences                                                             #
#                                                                                         #
# A long difference is the change in a region's lambda between a period t and g1, the     #
# period just before a cohort's treatment time g (Karim & Webb 2026, eq. 46). Each        #
# (t, g1) pair is a "cell" of cohort g. The treated regions of cohort g and their         #
# controls each have one long difference per cell.                                        #
###########################################################################################

def long_difference_rows(regions, t, g1, treated_time, treat, lambda_df, cells, time_to_index):

    # Long differences of the regions regions[j] in the cells (t[j], g1[j]) of the cohorts
    # treated_time[j]:
    #   diff        lambda_{r,t} - lambda_{r,g1} (NaN if the region is not observed in t or g1)
    #   n           observations behind the long difference, n_{r,t} + n_{r,g1}
    #   n_t         observations in period t, n_{r,t}
    #   index_g1, index_t   positions of lambda_{r,g1} and lambda_{r,t} in the first-stage
    #               results and in the covariance matrix of the lambdas (-1 if not observed)
    # `treat` labels the rows: 1 treated, 0 control, -1 only used by randomization inference.
    index_t, index_g1 = cells.rows(regions, t), cells.rows(regions, g1)
    lambdas = np.append(lambda_df["lambda"].to_numpy(), np.nan)     # (position -1 is the NaN)
    n_obs = np.append(cells.n, 0)
    index = pd.Series(t, dtype=object).map(time_to_index).to_numpy() - pd.Series(treated_time, dtype=object).map(time_to_index).to_numpy()
    return pd.DataFrame({"region": pd.Series(regions, dtype=object), "treated_time": pd.Series(treated_time, dtype=object),
                         "t": pd.Series(t, dtype=object), "g1": pd.Series(g1, dtype=object),
                         "diff": lambdas[index_t] - lambdas[index_g1], "treat": np.full(len(index_t), treat),
                         "n": n_obs[index_t] + n_obs[index_g1], "n_t": n_obs[index_t],
                         "index_g1": index_g1, "index_t": index_t, "time_since_treatment": index.astype(int)})


def cell_keys(df):

    # The (t, g1) cell of every row, as a list of tuples
    return list(zip(df["t"], df["g1"]))


def construct_diff_df(lambda_df, cells, treated_regions, treatment_times, time_to_index, match_to_these_dates, use_pre_controls,
                      jackknife=False, without=None, hint=""):

    # Build the long differences behind every ATT(r,t). `cells` are the region-period cells of
    # lambda_df. Returns
    #   diff_df     the long differences of the treated regions in their own cohort's cells
    #               (treat = 1) and those of their controls in the same cells (treat = 0)
    #   ri_diff_df  the long differences of the treated regions in the cells of the other cohorts
    #               (treat = -1), which randomization inference needs to give a region another
    #               region's treatment time
    # With `jackknife = True` the region `without` has been deleted: only diff_df is returned.
    treated = [(r, g) for r, g in zip(treated_regions, treatment_times) if not (jackknife and r == without)]

    def rows(columns, treat):
        # Long differences for a list of (region, t, g1, treated_time)
        regions, t, g1, treated_time = zip(*columns) if columns else ((), (), (), ())
        return long_difference_rows(regions, t, g1, treated_time, treat, lambda_df, cells, time_to_index)

    # Treated regions: one long difference for every period after g1 in which the region is observed
    columns = []
    for r, g in treated:
        g1 = match_to_these_dates[time_to_index[g] - 1]
        columns += [(r, t, g1, g) for t in cells.periods if t > g1 and cells.row(r, t) >= 0]
    diff_df = rows(columns, 1)

    # Control regions: the same cells as the treated regions
    difference_cells = list(dict.fromkeys(column[1:] for column in columns))
    treated_names = {r for r, _ in treated}
    columns = [(c, *cell) for c in cells.regions if c not in treated_names for cell in difference_cells]
    diff_df = pd.concat([diff_df, rows(columns, 0)], ignore_index=True)

    # Treated regions in the cells of the other cohorts, for randomization inference (and, with
    # use_pre_controls, as not-yet-treated controls)
    if not jackknife or use_pre_controls:
        ri_diff_df = rows([(r, *cell) for r, g in treated for cell in difference_cells if cell[2] != g], -1)

    # With use_pre_controls, a treated region is a control in the cells of other cohorts whose
    # period t comes before its own treatment time: move those rows to diff_df
    if use_pre_controls:
        treatment_time = dict(treated)
        not_yet = np.array([t < treatment_time[r] for r, t in zip(ri_diff_df["region"], ri_diff_df["t"])], dtype=bool)
        diff_df = pd.concat([diff_df, ri_diff_df[not_yet].assign(treat=0)], ignore_index=True)
        ri_diff_df = ri_diff_df[~not_yet]
        if set(diff_df["region"]) <= treated_names:
            # Without never-treated regions, drop the cells that have no treated-control pair
            diff_df = cells_with_both(diff_df)
            ri_diff_df = cells_in_both(ri_diff_df, diff_df)

    # Drop missing long differences, and then the cells left without a treated-control pair
    if diff_df["diff"].isna().any():
        diff_df = cells_with_both(diff_df.dropna(subset=["diff"]))
        if len(diff_df) == 0 and not jackknife:
            raise DiDIntError("Could not find a single pair of non-missing valued treated & untreated differences for the same (g,t) "
                              "group.\nUnable to compute any ATTs." + hint)
        if not jackknife:
            ri_diff_df = cells_in_both(ri_diff_df, diff_df).dropna(subset=["diff"])

    if jackknife:
        return diff_df.reset_index(drop=True)
    return diff_df.reset_index(drop=True), ri_diff_df.reset_index(drop=True)


def cells_with_both(df):

    # The rows of the (t, g1) cells that have a treated and a control long difference
    keys = cell_keys(df)
    treat = df["treat"].tolist()
    both = {key for key, d in zip(keys, treat) if d == 1} & {key for key, d in zip(keys, treat) if d == 0}
    return df[np.array([key in both for key in keys], dtype=bool)]


def cells_in_both(df, other):

    # The rows of df whose (t, g1) cell also occurs in `other`
    present = set(cell_keys(other))
    return df[np.array([key in present for key in cell_keys(df)], dtype=bool)]


def check_prior_to_ri(diff_df, ri_diff_df, has_base_period):

    # Randomization inference gives every region every cohort's treatment time in turn, so it
    # needs each region's long difference in every cell. Returns False, with a warning, if a
    # region lacks one, or if a treated region (which is then only used as a not-yet-treated
    # control) is not observed in the period before its own treatment.
    combined_df = pd.concat([diff_df, ri_diff_df], ignore_index=True)
    required_cells = set(cell_keys(combined_df))
    observed = combined_df[combined_df["diff"].notna()]
    found = set(zip(observed["region"], observed["t"], observed["g1"]))
    randomize = has_base_period and len(found) == len(required_cells) * combined_df["region"].nunique()
    if not randomize:
        warn("Randomization inference cannot be performed.\nDid not find all the non-missing values for differences required to "
             "implement randomization inference procedure.")
    return randomize


###########################################################################################
# Section 3: ATT(r,t), sub-aggregates and the aggregate ATT                               #
#                                                                                         #
# ATT(r,t) is estimated for every treated region r and post-treatment period t (Karim &   #
# Webb 2026, eq. 48). Every sub-aggregate is a weighted mean of ATT(r,t)'s and the        #
# aggregate ATT a weighted mean of sub-aggregates (eq. 49; Callaway & Sant'Anna 2021),    #
# so no regression ever pools long differences from different cells.                      #
###########################################################################################

class AggSpec(NamedTuple):
    suffix: str     # the suffix of its sub-aggregate columns (att_cohort, se_att_cohort, ...)
    keys: list      # its key columns as (results column, ATT(r,t) table column)


# The key columns define the groups of ATT(r,t)'s that are averaged. The results columns are
# the public output names.
SUB_AGG_SPECS = {
    "cohort": AggSpec("att_cohort", [("treatment_time", "gvar")]),
    "simple": AggSpec("att_gt", [("g1", "g1"), ("time", "t"), ("gvar", "gvar")]),
    "region": AggSpec("att_r", [("region", "region")]),
    "rgt": AggSpec("att_rgt", [("region", "region"), ("gvar", "gvar"), ("t", "t")]),
    "time": AggSpec("att_t", [("periods_post_treat", "periods_post_treat")]),
    "calendar": AggSpec("att_calendar", [("t", "t")]),
    # Policy aggregations (Austin, Strumpf, Karim & Webb 2026): the same groups within each
    # policy. "policy" has one sub-aggregate per policy, the policy's ATT itself.
    "policy": AggSpec("att_p", [("policy", "policy")]),
    "policy_gt": AggSpec("att_gt", [("policy", "policy"), ("g1", "g1"), ("time", "t"), ("gvar", "gvar")]),
    "policy_cohort": AggSpec("att_cohort", [("policy", "policy"), ("treatment_time", "gvar")]),
    "policy_calendar": AggSpec("att_calendar", [("policy", "policy"), ("t", "t")]),
    "policy_time": AggSpec("att_t", [("policy", "policy"), ("periods_post_treat", "periods_post_treat")]),
}


def is_policy_agg(agg):
    return agg.startswith("policy")


def group_columns(agg):

    # Columns of the ATT(r,t) table that define the groups of an aggregation
    return [att_col for _, att_col in SUB_AGG_SPECS[agg].keys]


def inference_columns(estimate):

    # Inference columns reported for an estimate column, e.g. "att_p" -> "se_att_p", ...
    return [prefix + estimate for prefix in ["se_", "pval_", "jknifese_", "jknifepval_", "ri_pval_"]]


class PolicyOptions(NamedTuple):
    labels: dict            # the policy of every treated region
    pooled: bool = False    # also report the pooled ATT across policies
    weighting: str = "equal"


def default_policy_options(treated_regions):

    # Policy options when none are given: one common policy, no pooling
    return PolicyOptions({r: DEFAULT_POLICY for r in treated_regions})


def att_rt_cells(att_rt):

    # The (cohort, period) cells of the observed ATT(r,t)'s, with their base period and event time
    columns = ["gvar", "t", "g1", "periods_post_treat"]
    return pd.DataFrame(sorted(set(zip(*(att_rt[col] for col in columns)))), columns=columns)


def result_key(results, i, agg):

    # Key tuple of results row i
    return tuple(results[col][i] for col, _ in SUB_AGG_SPECS[agg].keys)


def init_results(agg, nrows, pooled=False):

    # Table of results (a dictionary of columns, each a list) with the public column names in
    # their order: key columns, sub-aggregate ATT, top-level ATT and its inference,
    # sub-aggregate inference, weights.
    # The top-level ATT is the aggregate ATT (agg_att) for the non-policy aggregations. For the
    # policy aggregations it is each policy's ATT (att_p, on the first row of the policy; for
    # agg = "policy" it is the sub-aggregate itself) and, with `pooled`, the pooled ATT across
    # policies (att_pool) with each policy's weight in it (policy_weights).
    spec = SUB_AGG_SPECS[agg]
    top_level = []
    if not is_policy_agg(agg):
        top_level = ["agg_att", *inference_columns("agg_att")]
    else:
        if agg != "policy":
            top_level += ["att_p", *inference_columns("att_p")]
        if pooled:
            top_level += ["att_pool", *inference_columns("att_pool")]

    columns = [col for col, _ in spec.keys] + [spec.suffix, *top_level, "nperm", *inference_columns(spec.suffix), "weights"]
    if pooled:
        columns.append("policy_weights")
    return {col: [missing] * nrows for col in columns}


def set_estimate(results, name, row, estimate):

    # Write an estimate with its HC standard error and p-value into a row of the results
    results[name][row], results["se_" + name][row], results["pval_" + name][row] = estimate


def slope_change_term(fit, index_t, index_g1, target):

    # Covariate terms of integrated long differences (Karim & Webb 2026, eqs. 46-47):
    # (gamma_{source,t} - gamma_{source,g1})' xbar_{target,t}, the change in each source region's
    # slopes evaluated at the target (treated) region's period-t covariate means. Because f(X) is
    # linear, integrating over the target's covariate distribution reduces to its mean.
    # index_t and index_g1 are the numbers of the source regions' cells, target that of the
    # target region's cell in period t.
    return (fit.slopes[index_t] - fit.slopes[index_g1]) @ fit.xbar[target]


class CellEffect(NamedTuple):
    region: str          # the ATT(r,t)
    t: object
    cell: int            # the number of the cell
    covariates: list     # the covariates dropped in that cell that are responsible
    collinear: list      # for each, whether it is collinear with others (or does not vary)


def control_rows_by_cell(diff_df):

    # Rows of the control long differences of each (t, g1) cell
    control_rows = {}
    keys = cell_keys(diff_df)
    for row in np.flatnonzero(diff_df["treat"].to_numpy() == 0):
        control_rows.setdefault(keys[row], []).append(row)
    return {key: np.array(rows) for key, rows in control_rows.items()}


NO_ROWS = np.zeros(0, dtype=int)


def dropped_covariate_effects(fit, diff_df):

    # ccc = "int": the ATT(r,t)'s that depend on which covariates a cell's regression drops.
    # A cell k that drops covariates (they do not vary there, or are collinear with covariates
    # listed before them) has slopes that its data do not determine: any multiple of a vector
    # n in the null space of its centered covariates can be added to them without changing its
    # fit. Its fitted value at covariate values x, ybar_k + gamma_k' (x - xbar_k), is the same
    # for all of those slopes if and only if n' (x - xbar_k) = 0 for every such n.
    # In ATT(r,t) the cells (r,g1), (c,t) and (c,g1) of the treated region r and of each of its
    # controls c are evaluated at x = xbar_{r,t} (Karim & Webb 2026, eqs. 46-47). The treated
    # cell (r,t) is evaluated at its own means and is never affected.
    # The condition is tested with a relative tolerance: |n' (xbar_{r,t} - xbar_k)| must not
    # exceed IDENTIFICATION_RTOL times sum_i |n_i| scale_i, where scale_i is the root mean
    # square of covariate i over the data.
    # Returns one entry (a CellEffect) per (ATT(r,t), cell) pair that fails it.
    if not fit.null_space:
        return []
    checks = NullSpaceChecks(fit)
    index_t, index_g1 = diff_df["index_t"].to_numpy(), diff_df["index_g1"].to_numpy()
    control_rows, keys = control_rows_by_cell(diff_df), cell_keys(diff_df)
    effects = []
    for row in np.flatnonzero(diff_df["treat"].to_numpy() == 1):
        controls = control_rows.get(keys[row], NO_ROWS)
        cells = np.concatenate([[index_g1[row]], index_t[controls], index_g1[controls]])
        for cell, covariates, collinear in checks.failures(cells, fit.xbar[index_t[row]]):
            effects.append(CellEffect(diff_df["region"].iat[row], diff_df["t"].iat[row], cell, covariates, collinear))
    return effects


class NullSpaceChecks:

    # For every cell k that drops covariates and every vector n of the basis of its null space:
    # n itself, n' xbar_k, the tolerance, the dropped covariate that the vector belongs to (its
    # last non-zero entry), and whether it is collinear with others (n has other non-zero
    # entries; a covariate that does not vary in the cell has the unit vector, see
    # null_space_basis)

    def __init__(self, fit):
        vectors = [(cell, n) for cell, basis in fit.null_space.items() for n in basis.T]
        self.cell = np.array([cell for cell, _ in vectors])
        self.n = np.array([n for _, n in vectors])
        self.own = np.sum(self.n * fit.xbar[self.cell], axis=1)
        self.tolerance = IDENTIFICATION_RTOL * (np.abs(self.n) @ fit.covariate_scale)
        self.dropped = [fit.covariates[np.flatnonzero(n)[-1]] for _, n in vectors]
        self.collinear = [int(np.count_nonzero(n)) > 1 for _, n in vectors]

        # The vectors of cell k are first[k], first[k] + 1, ..., first[k] + count[k] - 1
        self.count = np.zeros(len(fit.cells), dtype=int)
        self.first = np.zeros(len(fit.cells), dtype=int)
        cells, first, count = np.unique(self.cell, return_index=True, return_counts=True)
        self.first[cells], self.count[cells] = first, count

    def failures(self, cells, x):

        # The cells among `cells` whose fitted value at the covariate values x depends on their
        # dropped covariates, each with the covariates responsible
        cells = cells[(cells >= 0) & (self.count[cells] > 0)]
        if len(cells) == 0:
            return []
        count = self.count[cells]
        vectors = np.repeat(self.first[cells] - np.concatenate([[0], np.cumsum(count)[:-1]]), count) + np.arange(count.sum())
        fails = np.abs(self.n[vectors] @ x - self.own[vectors]) > self.tolerance[vectors]
        failed = {}
        for vector in vectors[fails]:
            failed.setdefault(int(self.cell[vector]), []).append(vector)
        return [(cell, [self.dropped[v] for v in found], [self.collinear[v] for v in found]) for cell, found in failed.items()]


def dropped_covariates_text(fit, effects):

    # The parts of the ccc = "int" warnings that name the covariates responsible: their list,
    # the reasons for dropping them (only those that occur: not varying within a cell, or being
    # collinear with covariates entered before them) and a note on the order of the covariates
    responsible = {cov for effect in effects for cov in effect.covariates}
    any_constant = any(not c for effect in effects for c in effect.collinear)
    any_collinear = any(c for effect in effects for c in effect.collinear)
    if any_constant and any_collinear:
        reason = "do not vary within those cells or are collinear with other covariates there"
    elif any_constant:
        reason = "do not vary within those cells"
    else:
        reason = "are collinear with other covariates within those cells"
    order = (" Which of the collinear covariates is dropped depends on the order in which they are entered in 'covariates'."
             if any_collinear else "")
    return join(cov for cov in fit.covariates if cov in responsible), reason, order


def affected_att_list(effects, diff_df, date_label):

    # The ATT(r,t)'s found by dropped_covariate_effects as text, by treated region with the
    # periods in parentheses, such as "34 (2000); 57 (1998 to 2000, 2002)". A range has every
    # period from its first to its last that has an ATT for that region.
    affected = {(effect.region, effect.t) for effect in effects}
    treated = diff_df[diff_df["treat"] == 1]
    by_region = []
    for region in sorted({region for region, _ in affected}):
        ranges = []
        previous = False
        for t in sorted(set(treated.loc[treated["region"] == region, "t"])):
            if (region, t) in affected:
                if previous:
                    ranges[-1][1] = t
                else:
                    ranges.append([t, t])
            previous = (region, t) in affected
        texts = [date_label(a) if a == b else f"{date_label(a)} to {date_label(b)}" for a, b in ranges]
        by_region.append(f"{region} ({', '.join(texts)})")
    return "; ".join(by_region)


def warn_dropped_covariates_int(fit, diff_df, date_label=str):

    # One warning with the ATT(r,t)'s found by dropped_covariate_effects and the
    # covariates responsible. Nothing is said about covariates that are dropped without
    # affecting any ATT(r,t).
    effects = dropped_covariate_effects(fit, diff_df)
    if not effects:
        return
    n_att = len({(effect.region, effect.t) for effect in effects})
    covariate_list, reason, order = dropped_covariates_text(fit, effects)
    warn(f"Under ccc = \"int\", {n_att} ATT(r,t) estimate" + (" rests" if n_att == 1 else "s rest")
         + f" on the assumption that some covariates have no effect in certain region-period cells: {covariate_list}"
         f". These covariates {reason}, so their effects there cannot be estimated, yet the cells are "
         f"evaluated at the treated region's covariate means, where the covariates take other values.{order}"
         f" ATT(r,t)'s affected, by region and period: {affected_att_list(effects, diff_df, date_label)}.")


def additive_att_shifts(shifts, diff_df, weighting):

    # The change in every ATT(r,t) when the lambda of every cell k changes by shifts[k] (ccc =
    # "add", where ATT(r,t) only depends on the lambdas): the change in the treated region's long
    # difference minus the weighted mean of the changes in its controls' long differences,
    # with the weights that build_att_rt uses. `shifts` has one column per direction in which
    # the lambdas move. Returns one row per treated long difference that has a control, and one
    # column per direction.
    index_t, index_g1 = diff_df["index_t"].to_numpy(), diff_df["index_g1"].to_numpy()
    n = diff_df["n"].to_numpy(dtype=float)
    control_rows, keys = control_rows_by_cell(diff_df), cell_keys(diff_df)

    # Each ATT(r,t) as a combination of the lambdas: a row of a sparse matrix
    columns, values, row_ends = [], [], [0]
    for row in np.flatnonzero(diff_df["treat"].to_numpy() == 1):
        controls = control_rows.get(keys[row], NO_ROWS)
        if len(controls) == 0:
            continue
        v = n[controls] if weighting in ("diff", "both") else np.ones(len(controls))
        v = v / v.sum()
        columns += [[index_t[row], index_g1[row]], index_t[controls], index_g1[controls]]
        values += [[1.0, -1.0], -v, v]
        row_ends.append(row_ends[-1] + 2 + 2 * len(controls))
    att = csr_array((np.concatenate(values), np.concatenate(columns), row_ends), shape=(len(row_ends) - 1, len(shifts)))
    return att @ shifts


def additive_warning_text(fit):

    # The parts of the ccc = "add" warning that do not depend on what is affected: how it
    # opens, and the likely causes
    opening = ("Under ccc = \"add\" the covariate slopes are less well determined than usual: the first-stage regression "
               f"has rank {fit.additive_rank[0]} where {fit.additive_rank[1]} is expected. The covariate-adjusted means "
               "(the lambdas) are therefore not uniquely determined: they depend on which of the equally good "
               "least-squares solutions is used. ")
    causes = (" Likely causes: a covariate that does not vary within any region-period cell of some region or of some "
              "period, or covariates that are collinear within cells.")
    return opening, causes


def involved_covariates(shifts):

    # The list of the covariates behind a set of directions
    return join(dict.fromkeys(cov for shift in shifts for cov in shift.covariates))


def warn_additive_identification(fit, diff_df=None, weighting="both"):

    # ccc = "add": one warning if the first-stage regression leaves the ATT(r,t)'s undetermined.
    # For every direction in which the lambdas can move (see additive_lambda_shifts), the
    # ATT(r,t)'s are recomputed with the lambdas moved along it. Under "add" the ATT(r,t)'s are
    # linear in the lambdas, so the change is the ATT(r,t) of the shifts themselves, and since
    # every least-squares solution is the package's solution plus a combination of these
    # directions, the ATTs are unique if and only if no direction changes them. An ATT(r,t)
    # counts as changed when it moves by more than IDENTIFICATION_RTOL times the largest shift
    # of a lambda. If none changes, nothing is said: the lambdas are not unique, but every
    # solution gives the same ATTs (for example a covariate that is constant within the cells
    # of a region and over time shifts every lambda of that region by the same amount, which
    # cancels in its long differences).
    # Without `diff_df` (didint_plot, which shows the lambdas themselves) the warning only says
    # that the lambdas are not uniquely determined.
    if not fit.lambda_shifts:
        return
    opening, causes = additive_warning_text(fit)
    if diff_df is None:
        warn(f"{opening}Covariates involved: {involved_covariates(fit.lambda_shifts)}.{causes}")
        return

    shifts = np.column_stack([direction.shift for direction in fit.lambda_shifts])
    changes = additive_att_shifts(shifts, diff_df, weighting)
    moved = np.abs(changes) > IDENTIFICATION_RTOL * np.max(np.abs(shifts), axis=0)
    n_changed = int(np.count_nonzero(moved.any(axis=1)))
    if n_changed == 0:
        return
    affecting = [direction for direction, moves in zip(fit.lambda_shifts, moved.any(axis=0)) if moves]
    warn(f"{opening}The ATT estimates are affected: {n_changed} ATT(r,t) estimate" + (" depends" if n_changed == 1 else "s depend")
         + f" on the solution used. Covariates involved: {involved_covariates(affecting)}.{causes}")


def build_att_rt(diff_df, weighting, hc, vcov_lambda=None, integration=None, policies=None):

    # The ATT(r,t) table: one row per treated region r and post-treatment period t, with
    #   ATT(r,t) = long difference of r - weighted mean of the long differences of its controls
    # (Karim & Webb 2026, eq. 48). It is computed as the treat coefficient of the weighted
    # regression of the long differences on [1, treat], using r's long difference and those of
    # the controls in the same (t, g1) cell, which also gives its HC standard error.
    # With `integration`, every long difference in the regression gains its covariate term
    # evaluated at r's covariate means (eqs. 46-47), so a control's long difference depends
    # on the treated region it is compared with.
    # The single treated row has leverage 1, so HC2-HC4 standard errors are NaN. With exactly
    # two rows (one control) the regression SE is degenerate and the edge-case SE is used
    # instead. An (r,t) without a control or whose regression cannot be estimated is dropped.
    # `policies` gives each treated region's policy (one common policy if not given); the
    # controls do not depend on it.
    treated_rows = np.flatnonzero(diff_df["treat"].to_numpy() == 1)
    order = sorted(treated_rows, key=lambda row: (diff_df["region"].iat[row], diff_df["treated_time"].iat[row], diff_df["t"].iat[row]))
    treated = diff_df.iloc[order]
    control_rows, keys = control_rows_by_cell(diff_df), cell_keys(diff_df)
    index_t, index_g1 = diff_df["index_t"].to_numpy(), diff_df["index_g1"].to_numpy()
    diff, n = diff_df["diff"].to_numpy(), diff_df["n"].to_numpy(dtype=float)

    estimates, n_controls = [], []
    for row in order:
        controls = control_rows.get(keys[row], NO_ROWS)
        n_controls.append(len(controls))
        if len(controls) == 0:
            estimates.append(FAILED_REGRESSION)
            continue
        rows = np.concatenate([[row], controls])
        X = np.ones((len(rows), 2))
        X[1:, 1] = 0.0
        Y = diff[rows]
        if integration is not None:
            Y = Y + slope_change_term(integration, index_t[rows], index_g1[rows], index_t[row])
        # Weights of the long differences: their observation counts n under weighting = "diff" or
        # "both", otherwise unweighted. The treated region's own weight cancels, so these only
        # weight the controls against each other.
        W = n[rows] if weighting in ("diff", "both") else None
        estimate = final_regression_results(X, Y, W=W, hc=hc)
        if len(Y) == 2:
            if integration is None:
                se = edge_case_se([(index_g1[i], index_t[i]) for i in rows], vcov_lambda)
            else:
                se = edge_case_se_integrated(integration, (index_t[row], index_g1[row]), (index_t[rows[1]], index_g1[rows[1]]))
            estimate = estimate._replace(se=se)
        estimates.append(estimate)

    att_rt = pd.DataFrame({
        "region": treated["region"], "gvar": treated["treated_time"], "t": treated["t"], "g1": treated["g1"],
        "periods_post_treat": treated["time_since_treatment"],
        "policy": [DEFAULT_POLICY if policies is None else policies[r] for r in treated["region"]],
        "att": pd.Series([e.att for e in estimates], index=treated.index, dtype=object),
        "se": pd.Series([e.se for e in estimates], index=treated.index, dtype=object),
        "pval": pd.Series([e.pval for e in estimates], index=treated.index, dtype=object),
        "n_t": treated["n_t"], "n": treated["n"], "n_controls": n_controls})
    att_rt = att_rt[np.array([count > 0 and not ismissing(e.att) for count, e in zip(n_controls, estimates)], dtype=bool)]
    if len(att_rt) == 0:
        raise DiDIntError("Could not estimate a single ATT(r,t): no treated region has a long difference with a valid control in the "
                          "same period.")
    return att_rt.reset_index(drop=True)


def treated_unit_weights(n_t, weighting):

    # Weight u_{r,t} of each ATT(r,t) within its sub-aggregate: n_{r,t}, the treated region's
    # observations in period t, under weighting = "att" or "both", and 1 otherwise. With these
    # weights a sub-aggregate is the effect on the average treated observation of its group
    # (the weights pi_{r|g,t} of Austin, Strumpf, Karim & Webb 2026, Section 3.1).
    # The three averages and what `weighting` weights in each:
    #   weighting   control c in an ATT(r,t)   ATT(r,t) in a sub-aggregate   sub-aggregate j in the aggregate
    #   "both"      n_{c,t} + n_{c,g1}         n_{r,t}                       N_j = sum of its n_{r,t}
    #   "att"       1                          n_{r,t}                       N_j
    #   "diff"      n_{c,t} + n_{c,g1}         1                             1
    #   "none"      1                          1                             1
    n_t = np.asarray(n_t, dtype=float)
    return n_t if weighting in ("att", "both") else np.ones_like(n_t)


def sub_aggregate_results(att_rt, agg, weighting, hc, pooled=False):

    # Each sub-aggregate is the u-weighted mean of the ATT(r,t)'s in its group (for the policy
    # aggregations, the same groups within each policy).
    # Its HC SE comes from the weighted regression of those ATT(r,t)'s on a constant. This treats
    # them as independent, which can understate the SE when they share controls; the jackknife
    # and the randomization inference do not have that problem.
    # A group with a single ATT(r,t) reports that ATT(r,t)'s own SE and p-value. The weight of a
    # group in the aggregate ATT (the second weighting level) is the sum of its n_t under
    # weighting = "att"/"both".
    spec = SUB_AGG_SPECS[agg]
    u = treated_unit_weights(att_rt["n_t"], weighting)
    rows_of_group = {}
    for row, key in enumerate(zip(*(att_rt[col] for col in group_columns(agg)))):
        rows_of_group.setdefault(key, []).append(row)

    # Groups in output order: by key, except regions, which use custom_sort_order
    groups = sorted(rows_of_group, key=lambda key: custom_sort_order(key[0]) if agg == "region" else key)

    results = init_results(agg, len(groups), pooled=pooled)
    for i, key in enumerate(groups):
        for (col, _), value in zip(spec.keys, key):
            results[col][i] = value
        rows = rows_of_group[key]
        if len(rows) == 1:
            estimate = Estimate(*(att_rt[col].iat[rows[0]] for col in ("att", "se", "pval")))
        else:
            estimate = final_regression_results(np.ones((len(rows), 1)), att_rt["att"].iloc[rows].to_numpy(dtype=float), W=u[rows], hc=hc)
        set_estimate(results, spec.suffix, i, estimate)
        if weighting in ("att", "both"):
            results["weights"][i] = float(att_rt["n_t"].iloc[rows].sum())
    return results


def custom_sort_order(r):

    # Sort key for region names: names that are not integers first, alphabetically, then
    # integer names in numeric order
    try:
        return (1, int(r), "")
    except ValueError:
        return (0, 0, r.lower())


def scale_weights_final(results, weighting):

    # Weights of the sub-aggregates in the aggregate ATT: their sums of n_t scaled to sum to
    # one under weighting = "att"/"both", none (equal weights) otherwise
    if weighting in ("att", "both"):
        total = sum(results["weights"])
        results["weights"] = [w / total for w in results["weights"]]
    return results


def weights_or_none(weights):

    # The weights as an array, or None when the estimates are weighted equally
    return None if any(ismissing(w) for w in weights) else np.array(weights, dtype=float)


def mean_of_estimates(results, suffix, rows, weights, hc):

    # The weighted mean of the estimates in some rows of the results, computed as their weighted
    # regression on a constant, which also gives its HC SE. A single estimate keeps its own SE
    # and p-value.
    if len(rows) == 1:
        return Estimate(results[suffix][rows[0]], results["se_" + suffix][rows[0]], results["pval_" + suffix][rows[0]])
    Y = np.array([results[suffix][row] for row in rows], dtype=float)
    return final_regression_results(np.ones((len(rows), 1)), Y, W=weights, hc=hc)


def aggregate_att(results, agg, weighting, hc):

    # Aggregate ATT: the weighted mean of the sub-aggregate ATTs (see mean_of_estimates). A
    # single sub-aggregate is the aggregate, so it reports that sub-aggregate's own SE and p-value.
    results = scale_weights_final(results, weighting)
    rows = range(len(results["weights"]))
    weights = weights_or_none(results["weights"])
    set_estimate(results, "agg_att", 0, mean_of_estimates(results, SUB_AGG_SPECS[agg].suffix, rows, weights, hc))
    return results


def policy_pool_weights(table, policies, policy_weighting):

    # Weight omega_p of each policy in the pooled ATT, from a table of ATT(r,t)'s: "equal" 1,
    # "treated_obs" the policy's treated observations (sum of n_t), "treated_cells" its number
    # of ATT(r,t)'s, "treated_regions" its number of treated regions. Normalized to sum to 1.
    weights = []
    for p in policies:
        rows = table[table["policy"] == p]
        if policy_weighting == "equal":
            weights.append(1.0)
        elif policy_weighting == "treated_obs":
            weights.append(float(rows["n_t"].sum()))
        elif policy_weighting == "treated_cells":
            weights.append(float(len(rows)))
        else:
            weights.append(float(rows["region"].nunique()))
    return np.array(weights) / sum(weights)


def policy_att_results(results, att_rt, agg, weighting, hc, policy):

    # Top-level estimates of the policy aggregations (Austin, Strumpf, Karim & Webb 2026). Each
    # policy's ATT_p is the weighted mean of that policy's sub-aggregates, with its HC SE from
    # the weighted regression of those sub-aggregates on a constant, as aggregate_att does across
    # all sub-aggregates (a single sub-aggregate reports its own SE). It is written on the first
    # row of the policy. For agg = "policy" the sub-aggregate is ATT_p itself.
    policies = list(dict.fromkeys(results["policy"]))
    rows_of_policy = {p: [i for i, label in enumerate(results["policy"]) if label == p] for p in policies}

    # Weights of the sub-aggregates, normalized within each policy. agg = "policy" has no
    # sub-aggregates below the policy's ATT, so it has none.
    if agg == "policy":
        results["weights"] = [missing] * len(results["weights"])
    else:
        for rows in rows_of_policy.values():
            total = sum(results["weights"][row] for row in rows)
            for row in rows:
                results["weights"][row] = results["weights"][row] / total
            set_estimate(results, "att_p", rows[0], mean_of_estimates(results, SUB_AGG_SPECS[agg].suffix, rows,
                                                                    weights_or_none([results["weights"][row] for row in rows]), hc))

    # Pooled ATT across policies: ATT_pool = sum_p omega_p ATT_p, with its HC SE from the
    # weighted regression of the ATT_p's on a constant (number of policies - 1 degrees of
    # freedom). With a single policy it is that policy's ATT.
    if policy.pooled:
        first_rows = [rows[0] for rows in rows_of_policy.values()]
        omega = policy_pool_weights(att_rt, policies, policy.weighting)
        for row, weight in zip(first_rows, omega):
            results["policy_weights"][row] = weight
        set_estimate(results, "att_pool", 0, mean_of_estimates(results, "att_p", first_rows, omega, hc))
    return results


###########################################################################################
# Section 4: Regressions and edge-case standard errors                                    #
###########################################################################################

class Estimate(NamedTuple):
    att: object
    se: object
    pval: object


FAILED_REGRESSION = Estimate(missing, missing, missing)


def two_sided_pvalue(statistic, degrees_of_freedom):

    # Two-sided p-value of a statistic from a t distribution
    return 2 * (1 - stdtr(degrees_of_freedom, np.abs(statistic)))


def final_regression_results(X, Y, W=None, hc="hc1"):

    # Least squares of Y on X, weighted by W if weights are given, for the small second-stage
    # regressions (an ATT(r,t) from long differences, a sub-aggregate from ATT(r,t)'s, the
    # aggregate from sub-aggregates). Rows with a missing value (NaN) are dropped. Returns the
    # last coefficient, its HC standard error and its two-sided p-value from a t distribution
    # with n - k degrees of freedom. The standard error and p-value are missing when there are
    # no residual degrees of freedom.
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(Y)
    if W is not None:
        valid &= ~np.isnan(W)
        W = W[valid]
    X, Y = X[valid], Y[valid]

    n, k = X.shape
    if n < k:
        warn(f"Insufficient observations after dropping missing values (n = {n}, k = {k})")
        return FAILED_REGRESSION

    # Weighted least squares is ordinary least squares on rows scaled by the square root of
    # their (normalized) weights
    if W is not None:
        sw = np.sqrt(W / W.sum())
        X, Y = X * sw[:, None], Y * sw
    beta_hat = safe_solve(X, Y)
    if ismissing(beta_hat):
        return FAILED_REGRESSION
    if n == k:
        return Estimate(beta_hat[-1], missing, missing)
    with np.errstate(all="ignore"):
        beta_hat_se = np.sqrt(compute_hc_covariance(X, Y - X @ beta_hat, hc)[-1, -1])
        return Estimate(beta_hat[-1], beta_hat_se, two_sided_pvalue(beta_hat[-1] / beta_hat_se, n - k))


# Edge case: an ATT(r,t) with exactly one control c. Its regression has two rows and two
# parameters, fits both rows exactly, and has no residuals to build a standard error from.
# With edgecase = True the variance is instead recovered from the first stage:
#   ATT(r,t) = (lambda_{r,t} - lambda_{r,g1}) - (lambda_{c,t} - lambda_{c,g1}),
# a combination of four first-stage estimates whose covariances the first stage can provide.
# Both functions below assume that observations in different region-period cells are
# independent, as in repeated cross-sections. With panel data the same individuals appear in a
# region's g1 and t cells, their estimates are correlated, and that covariance is omitted.

# A variance below this share of the largest of the four counts as zero
ZERO_VARIANCE_RTOL = 1e-20


def has_zero_or_undefined_variance(variances):

    # Is one of the four variances NaN, infinite or zero? Rounding can leave a tiny number in
    # place of a zero, so a variance counts as zero next to a much larger one.
    return not np.all(np.isfinite(variances)) or bool(np.min(variances) <= ZERO_VARIANCE_RTOL * np.max(variances))


def edge_case_se(lambda_indices, vcov_lambda):

    # Edge-case SE without integrated covariate terms (every ccc without covariates; "hom",
    # "region" and "time" with covariates). With a = (-1, 1, 1, -1) on (lambda_{r,g1},
    # lambda_{r,t}, lambda_{c,g1}, lambda_{c,t}),
    #   Var(ATT) = a' V a
    #            = the four variances - 2 Cov(lambda_{r,g1}, lambda_{r,t}) - 2 Cov(lambda_{c,g1}, lambda_{c,t})
    #              - 2 Cov(diff_r, diff_c),
    # where V is the covariance matrix of the lambdas (vcov_lambda) and diff_r, diff_c are the
    # two long differences. Which covariances are nonzero depends on the ccc (under "int" all
    # of them are zero, as every cell is estimated separately), so one formula serves them all.
    # Each element of lambda_indices is (index of lambda_g1, index of lambda_t) for one region.
    # Without the covariance matrix (edgecase = False) the SE is missing.
    if vcov_lambda is None:
        return missing
    (r_g1, r_t), (c_g1, c_t) = lambda_indices
    V = vcov_lambda[np.ix_([r_g1, r_t, c_g1, c_t], [r_g1, r_t, c_g1, c_t])]

    # If any of the variance terms for lambda are 0, NaN, or Inf then the var(ATT) is not computable
    if has_zero_or_undefined_variance(np.diag(V)):
        return missing
    a = np.array([-1.0, 1.0, 1.0, -1.0])
    with np.errstate(invalid="ignore"):
        return np.sqrt(a @ V @ a)


def edge_case_se_integrated(fit, treated, control):

    # Edge-case SE of an integrated ATT(r,t) with a single control under ccc = "int" with
    # covariates, where the covariate terms of the long differences (Karim & Webb 2026,
    # eqs. 46-47) do not cancel. With xbar = xbar_{r,t}, the covariate means of the treated
    # cell, ATT(r,t) combines the fitted values of four cells' regressions at xbar:
    #   ATT(r,t) = (lambda_{r,t} + gamma_{r,t}' xbar) - (lambda_{r,g1} + gamma_{r,g1}' xbar)
    #            - (lambda_{c,t} + gamma_{c,t}' xbar) + (lambda_{c,g1} + gamma_{c,g1}' xbar).
    # The variance is taken conditional on the observed covariates, so xbar is fixed. The four
    # regressions use separate observations and are independent, so the variances of the four
    # fitted values add up:
    #   Var(ATT(r,t) | X) = sum over the 4 cells k of
    #                       Var(lambda_k) + 2 xbar' Cov(gamma_k, lambda_k) + xbar' Var(gamma_k) xbar
    #                     = sum over k of a' V_k a,   a = (1, xbar),
    # with V_k the HC covariance of cell k's (lambda, gamma). The sampling variability of
    # xbar_{r,t} itself is not included. Without covariates this is the sum of the four
    # Var(lambda_k), which is what edge_case_se computes.
    # Like every edge-case SE it assumes that the cells are independent, which holds for
    # repeated cross-sections but not for panel data.
    # `treated` and `control` are the numbers of the region's cells in t and in g1.
    cells = [int(cell) for cell in (*treated, *control)]
    if not all(cell in fit.cell_vcov for cell in cells):
        return missing
    a = np.concatenate([[1.0], fit.xbar[cells[0]]])
    variances = np.array([a @ fit.cell_vcov[cell] @ a for cell in cells])

    # As in edge_case_se, the variance is not computable if that of any cell is 0, NaN or Inf
    return missing if has_zero_or_undefined_variance(variances) else np.sqrt(variances.sum())


###########################################################################################
# Section 5: Jackknife                                                                    #
###########################################################################################

def jackknife_procedure(results, att_rt, diff_df, agg, weighting, use_pre_controls, truejack, observations, ccc,
                        treated_regions, treatment_times, time_to_index, match_to_these_dates, integration=None, policy=None):

    # Delete-one-region (cluster) jackknife: the CV3J variance estimator, centered at the mean
    # of the delete-one estimates (MacKinnon, Nielsen & Webb 2023; Karim & Webb 2026, eq. 87).
    # Each region is deleted as a treated
    # region and as a control, and the same weighted means are recomputed, at every level of the
    # output: the sub-aggregates, the aggregate ATT or each policy's ATT, and the pooled ATT.
    # Deleting a region leaves the other regions' lambdas and slopes unchanged under ccc = "int"
    # and "region", or is taken to under truejack = False, so the batched engine evaluates all
    # deletions in one pass. With truejack = True (ccc not "int" or "region") the first stage is
    # re-estimated without the region, since its lambdas then depend on the other regions.
    policy = default_policy_options(treated_regions) if policy is None else policy

    # A jackknife needs at least 2 treated and 2 control regions; otherwise every jackknife
    # SE and p-value stays missing
    treat = diff_df["treat"].to_numpy()
    if diff_df["region"][treat == 1].nunique() < 2 or diff_df["region"][treat == 0].nunique() < 2:
        warn("Need at least 2 treated regions and 2 control regions to do jackknife procedure.")
        return results

    # PART ONE: THE DELETE-ONE ESTIMATES, ONE ROW PER DELETED REGION
    # top_jacks holds the aggregate ATT, or for the policy aggregations the pooled ATT;
    # policy_jacks holds each policy's ATT_p; sub_jacks the sub-aggregates
    cells = att_rt_cells(att_rt)
    observed_labels = dict(zip(treated_regions, treatment_times))
    all_regions = diff_df["region"].unique().tolist()
    n_regions = len(all_regions)
    policy_names, policy_code = engine.policy_coding(results, agg, policy.labels)
    if not truejack:
        # Fast jackknife: every row of the assignment matrix is the observed assignment, and
        # row h switches region h off as a treated region and as a control. The weights
        # renormalize automatically.
        data = engine.build_engine(diff_df, cells, all_regions, weighting, integration=integration)
        L_observed, P_observed = engine.assignment_row(all_regions, observed_labels, policy.labels, policy_code)
        sub_jacks, policy_jacks, top_jacks = engine.engine_estimates(
            data, results, agg, weighting, use_pre_controls, np.tile(L_observed, (n_regions, 1)), np.tile(P_observed, (n_regions, 1)),
            active=~np.eye(n_regions, dtype=bool), policy_names=policy_names, policy_weighting=policy.weighting)
    else:
        # True jackknife: re-estimate the first stage without region h, rebuild the long
        # differences, and evaluate the observed assignment of the remaining regions. The
        # re-estimation decides anew which collinear covariates to drop, as removing a region
        # can create or remove collinearity; it does not repeat the full sample's warnings.
        estimates = []
        for without in all_regions:
            remaining = [r for r in all_regions if r != without]
            data_h = observations.without(without)
            lambda_h, _, _ = first_stage(data_h, ccc, warn=False)
            diff_h = construct_diff_df(lambda_h, data_h.cells, treated_regions, treatment_times, time_to_index, match_to_these_dates,
                                       use_pre_controls, jackknife=True, without=without)
            data = engine.build_engine(diff_h, cells, remaining, weighting)
            L_h, P_h = engine.assignment_row(remaining, observed_labels, policy.labels, policy_code)
            estimates.append(engine.engine_estimates(data, results, agg, weighting, use_pre_controls, L_h[None, :], P_h[None, :],
                                                     policy_names=policy_names, policy_weighting=policy.weighting))
        sub_jacks, policy_jacks, top_jacks = (np.concatenate(level) for level in zip(*estimates))

    # PART TWO: JACKKNIFE STANDARD ERRORS AND P-VALUES
    # Treated regions behind a set of ATT(r,t)'s, and control regions in their cells
    controls_of_cell = {}
    for key, r, d in zip(cell_keys(diff_df), diff_df["region"], treat):
        if d == 0:
            controls_of_cell.setdefault(key, set()).add(r)

    def region_counts(rows):
        group = att_rt.iloc[rows]
        return group["region"].nunique(), len(set().union(*(controls_of_cell[key] for key in set(cell_keys(group)))))

    # Sub-aggregates. A sub-aggregate gets no jackknife SE unless its ATT(r,t)'s involve at
    # least 2 treated regions and their cells at least 2 control regions, and every deletion
    # leaves it defined. The single-region sub-aggregates of "region" and "rgt" never do.
    suffix = SUB_AGG_SPECS[agg].suffix
    rows_of_group = {}
    for row, key in enumerate(zip(*(att_rt[col] for col in group_columns(agg)))):
        rows_of_group.setdefault(key, []).append(row)
    for i in range(len(results[suffix])):
        n_group_treated, n_group_control = region_counts(rows_of_group[result_key(results, i, agg)])
        if n_group_treated >= 2 and n_group_control >= 2 and np.isfinite(sub_jacks[:, i]).all():
            results["jknifese_" + suffix][i], results["jknifepval_" + suffix][i] = jackknife_se_pval(sub_jacks[:, i], results[suffix][i])

    # Aggregate ATT, over the deletions that leave it defined. A deletion that removes every
    # treated region of a sub-aggregate leaves that sub-aggregate undefined (so it has no
    # jackknife SE, above), and the aggregate for that deletion is the mean over the remaining
    # sub-aggregates.
    if not is_policy_agg(agg):
        results["jknifese_agg_att"][0], results["jknifepval_agg_att"][0] = jackknife_se_pval(top_jacks, results["agg_att"][0])
        return results

    # Each policy's ATT_p, if the policy has at least 2 treated regions, its cells at least 2
    # control regions, and every deletion leaves it defined (for agg = "policy" it is the
    # sub-aggregate handled above)
    if agg != "policy":
        for j, p in enumerate(policy_names):
            n_policy_treated, n_policy_control = region_counts(np.flatnonzero(att_rt["policy"] == p))
            if n_policy_treated >= 2 and n_policy_control >= 2 and np.isfinite(policy_jacks[:, j]).all():
                row = results["policy"].index(p)
                se, pval = jackknife_se_pval(policy_jacks[:, j], results["att_p"][row])
                results["jknifese_att_p"][row], results["jknifepval_att_p"][row] = se, pval

    # Pooled ATT across policies. A deletion that removes a policy's only treated region leaves
    # the pool defined over the other policies.
    if policy.pooled:
        results["jknifese_att_pool"][0], results["jknifepval_att_pool"][0] = jackknife_se_pval(top_jacks, results["att_pool"][0])
    return results


def jackknife_se_pval(estimates, full_sample):

    # Jackknife SE sqrt((n-1)/n * sum_h (theta_h - theta_bar)^2) over the n delete-one estimates
    # theta_h that are defined, centered at their mean theta_bar (the CV3J estimator of
    # MacKinnon, Nielsen & Webb 2023; Karim & Webb 2026, eq. 87), and the two-sided p-value of
    # the full-sample estimate from a t(n-1) distribution
    estimates = estimates[np.isfinite(estimates)]
    n = len(estimates)
    if n < 2:
        return missing, missing
    se = np.sqrt(np.sum((estimates - estimates.mean()) ** 2) * ((n - 1) / n))
    with np.errstate(all="ignore"):
        return se, two_sided_pvalue(np.float64(full_sample) / se, n - 1)


###########################################################################################
# Section 6: Randomization inference                                                      #
###########################################################################################

# Number of permutations that randomization inference evaluates at a time
RI_BATCH_SIZE = 500


def randomization_inference(results, att_rt, long_diffs, agg, weighting, use_pre_controls, treated_regions, treatment_times,
                            nperm, ri_kernel_cutoff, seed, integration=None, policy=None):

    # Randomization inference (MacKinnon & Webb 2020): give the observed (treatment time, policy)
    # labels to other regions, recompute the same estimates for each alternative assignment, and
    # compare them with the observed estimates. A p-value is reported at every level of the
    # output: every sub-aggregate, the aggregate ATT or each policy's ATT, and the pooled ATT.
    # long_diffs holds every region's long difference in every cell. The first stage does not
    # depend on the assignment, so the batched engine evaluates all permutations from the same
    # lambdas, slopes and covariate means.
    policy = default_policy_options(treated_regions) if policy is None else policy

    # PART ONE: THE ALTERNATIVE ASSIGNMENTS OF THE (TREATMENT TIME, POLICY) LABELS
    # All of them if there are at most `nperm`, otherwise `nperm` distinct random ones
    data = engine.build_engine(long_diffs, att_rt_cells(att_rt), long_diffs["region"].unique().tolist(), weighting, integration=integration)
    original_treated = long_diffs[long_diffs["treat"] == 1]
    policy_names, policy_code = engine.policy_coding(results, agg, policy.labels)
    L_observed, P_observed = engine.assignment_row(data.regions, dict(zip(original_treated["region"], original_treated["treated_time"])),
                                                   policy.labels, policy_code)
    rng = random.Random(seed)
    L, P, _ = engine.ri_assignment_draws(L_observed, P_observed, nperm, rng)
    nperm = check_number_of_permutations(nperm, len(L))

    # PART TWO: COMPUTE THE PLACEBO SUB-AGGREGATE AND TOP-LEVEL ATTS FOR EVERY PERMUTATION
    # att_ri holds the placebo aggregate ATT, or for the policy aggregations the pooled ATT;
    # att_ri_policy holds each policy's placebo ATT_p. The statistic is the estimate itself (not
    # a t-statistic), and a placebo sub-aggregate is compared with the observed sub-aggregate
    # that has the same key. "region" and "rgt" have one treated region per sub-aggregate and use
    # stand-in regions instead (see region_level_ri_estimates).
    observed_cohort = dict(zip(treated_regions, treatment_times))
    estimates = []
    for start in range(0, nperm, RI_BATCH_SIZE):
        batch = slice(start, start + RI_BATCH_SIZE)
        if agg in ("region", "rgt"):
            estimates.append(engine.region_level_ri_estimates(data, results, agg, weighting, use_pre_controls, L[batch],
                                                              observed_cohort, rng))
        else:
            estimates.append(engine.engine_estimates(data, results, agg, weighting, use_pre_controls, L[batch], P[batch],
                                                     policy_names=policy_names, policy_weighting=policy.weighting))
    att_ri_sub, att_ri_policy, att_ri = (np.concatenate(level) for level in zip(*estimates))

    # PART THREE: COMPUTE P-VALS BASED ON THE PLACEBO ESTIMATES
    pvalue = ri_pvalue_function(nperm, ri_kernel_cutoff)
    suffix = SUB_AGG_SPECS[agg].suffix
    for i in range(len(results[suffix])):
        results["ri_pval_" + suffix][i] = pvalue(att_ri_sub[:, i], results[suffix][i])
    if not is_policy_agg(agg):
        results["ri_pval_agg_att"][0] = pvalue(att_ri, results["agg_att"][0])
    else:
        if agg != "policy":
            for j, p in enumerate(policy_names):
                row = results["policy"].index(p)
                results["ri_pval_att_p"][row] = pvalue(att_ri_policy[:, j], results["att_p"][row])
        if policy.pooled:
            results["ri_pval_att_pool"][0] = pvalue(att_ri, results["att_pool"][0])
    # nperm is the number of permutations used
    results["nperm"][0] = float(nperm)
    return results


def check_number_of_permutations(nperm, n_drawn):

    # The number of permutations used, with a warning if fewer exist than were asked for and if
    # there are few of them
    if n_drawn < nperm:
        warn(f"'nperm' was set to {nperm} but only {n_drawn} unique permutations exist.\nSetting 'nperm' to {n_drawn}.")
        nperm = n_drawn
    if nperm < 399:
        warn("'nperm' is less than 399!")
    return nperm


def ri_pvalue_function(nperm, ri_kernel_cutoff):

    # The kernel-smoothed p-value when fewer than ri_kernel_cutoff permutations were used,
    # whether they are all the permutations that exist or a sample of them; otherwise the
    # ordinary p-value (Karim & Webb 2026, Section 11.6). With a single permutation there is
    # nothing to smooth.
    return ri_pvalue_kernel if 2 <= nperm < ri_kernel_cutoff else ri_pvalue


# Tolerance for ties between a placebo estimate and the observed estimate, relative to the
# largest of them in absolute value
RI_TIE_RTOL = float(np.sqrt(np.finfo(float).eps))


def ri_pvalue(att_ri, observed):

    # RI p-value p = (1 + #{|T*| >= |T|}) / (S + 1) over the S finite placebo estimates T*,
    # the more conservative of the two versions in MacKinnon & Webb (2020).
    # Ties count as hits. A placebo assignment that leaves a group's treated regions and
    # its controls unchanged (common with use_pre_controls = True) reproduces the observed
    # estimate exactly in exact arithmetic, but the two are computed along different paths
    # and can differ by rounding (~1e-16), which also varies from one computer to another.
    # Treating |T*| as a tie when it is within RI_TIE_RTOL times the largest estimate (observed
    # or placebo) of |T| keeps the count deterministic, also when T is zero up to rounding:
    # every |T*| is then a hit, and p = 1. Returns missing if there is no finite placebo estimate or if the observed
    # estimate is missing or not finite.
    finite_att_ri = att_ri[np.isfinite(att_ri)]
    n_placebo = len(finite_att_ri)
    if n_placebo == 0 or ismissing(observed) or not np.isfinite(observed):
        return missing
    magnitudes = np.abs(finite_att_ri)
    threshold = abs(observed) - RI_TIE_RTOL * max(abs(observed), magnitudes.max())
    n_hits = int(np.count_nonzero(magnitudes >= threshold))
    return (1 + n_hits) / (n_placebo + 1)


def ri_pvalue_kernel(att_ri, observed):

    # Kernel-smoothed RI p-value (Racine & MacKinnon 2007):
    #   p = 1 - (1/S) sum_j Phi((|T| - |T*_j|) / h),   h = 1.575 sd(T*) S^(-4/9),
    # over the S finite placebo estimates T*, with Phi the standard normal CDF and sd the sample
    # standard deviation of the signed T*. With few permutations the ordinary p-value can only
    # take a few values; smoothing the indicator |T*| >= |T| lets it move continuously with T.
    # Falls back to the ordinary p-value if S < 2 or if the T* do not vary (their sd is zero up
    # to rounding, or not finite). Returns missing if the observed estimate is not finite.
    finite_att_ri = att_ri[np.isfinite(att_ri)]
    n_placebo = len(finite_att_ri)
    if n_placebo == 0 or ismissing(observed) or not np.isfinite(observed):
        return missing
    sd = np.std(finite_att_ri, ddof=1) if n_placebo >= 2 else np.nan
    if not (np.isfinite(sd) and sd > RI_TIE_RTOL * np.max(np.abs(finite_att_ri))):
        return ri_pvalue(att_ri, observed)
    h = 1.575 * sd * n_placebo ** (-4 / 9)
    return 1 - np.mean(ndtr((abs(observed) - np.abs(finite_att_ri)) / h))
