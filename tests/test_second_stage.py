"""The second stage: ATT(r,t)'s first, then their weighted means. Uses a small deterministic panel (helpers.small_panel)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hand_built import Y, run_construct_diff_df
from helpers import *

STAGGERED = {"s1": 2003, "s2": 2003, "s3": 2005, "s4": 2005}
COMMON = {"s1": 2004, "s2": 2004, "s3": 2004}


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("use_pre_controls", [False, True])
def test_the_batched_engine_reproduces_the_regression_based_estimates(use_pre_controls, weighting):
    # The jackknife and the randomization inference recompute estimates with the batched engine; at the
    # observed assignment it must reproduce every sub-aggregate and aggregate (more in test_engine.py)
    diff_df, ri_diff_df = run_construct_diff_df(use_pre_controls)
    long_diffs = pd.concat([diff_df, ri_diff_df], ignore_index=True)
    att_rt = est.build_att_rt(diff_df, weighting, "hc1")
    regions = long_diffs["region"].unique().tolist()
    data = engine.build_engine(long_diffs, est.att_rt_cells(att_rt), regions, weighting)
    L, P = engine.assignment_row(regions, {"A": Y(2005), "B": Y(2007)}, {"A": "1", "B": "1"}, {"1": 1})
    for agg in AGGS:
        results = est.aggregate_att(est.sub_aggregate_results(att_rt, agg, weighting, "hc1"), agg, weighting, "hc1")
        estimates = engine.engine_estimates(data, results, agg, weighting, use_pre_controls, L[None, :], P[None, :])
        assert close(estimates.sub[0], results[suffix_of(agg)])
        assert close(estimates.top, results["agg_att"][:1])


def test_zero_effect_with_parallel_trends_and_no_noise():
    # Every agg returns 0 for every weighting and use_pre_controls, whatever the cell sizes
    data = small_panel(STAGGERED)
    for agg in AGGS:
        for weighting in WEIGHTINGS:
            for use_pre_controls in (False, True):
                results = run_small(data, STAGGERED, agg=agg, weighting=weighting, use_pre_controls=use_pre_controls)
                assert np.abs(numbers(results[suffix_of(agg)])).max() < 1e-10
                assert abs(results["agg_att"][0]) < 1e-10


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_weight_of_an_att_rt_within_its_sub_aggregate(weighting):
    # n_{r,t} under "att" and "both", 1 under "diff" and "none". Two cohorts; the treated regions have
    # different numbers of observations per period.
    cohorts = {"s1": 2004, "s2": 2004, "s3": 2005}
    data = small_panel(cohorts, n_regions=6, effect=1.0, noise=0.3)
    rgt = run_small(data, cohorts, agg="rgt", weighting=weighting)
    n_t = np.array([len(cell_rows(data, r, t.year)) for r, t in zip(rgt["region"], rgt["t"])], dtype=float)
    assert len(set(n_t)) > 1
    u = n_t if weighting in ("both", "att") else np.ones(len(rgt))
    assert (est.treated_unit_weights(n_t, weighting) == u).all()

    # Every sub-aggregate is the u-weighted mean of its ATT(r,t)'s
    att = numbers(rgt["att_rgt"])

    def mean_over(rows):
        rows = rows.to_numpy()
        return np.sum(u[rows] * att[rows]) / np.sum(u[rows])

    cohort = run_small(data, cohorts, agg="cohort", weighting=weighting)
    assert close(cohort["att_cohort"], [mean_over(rgt["gvar"] == g) for g in cohort["treatment_time"]])
    simple = run_small(data, cohorts, agg="simple", weighting=weighting)
    assert close(simple["att_gt"], [mean_over((rgt["gvar"] == g) & (rgt["t"] == t)) for g, t in zip(simple["gvar"], simple["time"])])
    by_region = run_small(data, cohorts, agg="region", weighting=weighting)
    assert close(by_region["att_r"], [mean_over(rgt["region"] == r) for r in by_region["region"]])


def test_the_aggregate_att_is_the_same_for_every_agg_under_att_and_both():
    # DID-INT paper, eq. 49 with the weights of eq. 84
    data = small_panel(STAGGERED, effect=1.0, noise=0.3)
    for weighting in ("att", "both"):
        for use_pre_controls in (False, True):
            atts = [run_small(data, STAGGERED, agg=agg, weighting=weighting, use_pre_controls=use_pre_controls)["agg_att"][0]
                    for agg in AGGS]
            assert close(atts, atts[:1] * len(atts))


def test_standard_errors_of_groups_with_a_single_att_rt_and_under_hc2_to_hc4():
    # One treated region per cohort, so every "simple" cell holds a single ATT(r,t) and reports its SE and p-value
    cohorts = {"s1": 2003, "s3": 2005}
    data = small_panel(cohorts, effect=1.0, noise=0.3)
    simple, rgt = run_small(data, cohorts, agg="simple"), run_small(data, cohorts, agg="rgt")
    for row in simple.itertuples():
        same = rgt[(rgt["gvar"] == row.gvar) & (rgt["t"] == row.time)].iloc[0]
        assert row.se_att_gt == same["se_att_rgt"] and row.pval_att_gt == same["pval_att_rgt"]
    # A single treated row has leverage 1, so HC2, HC3 and HC4 SEs of ATT(r,t) are NaN (not missing)
    for hc in ("hc2", "hc3", "hc4"):
        se = run_small(data, cohorts, agg="rgt", hc=hc)["se_att_rgt"]
        assert not any(value is pd.NA for value in se) and np.isnan(numbers(se)).all()


def test_the_base_period():
    # Staggered adoption: long differences are taken from the period before treatment, so a shock in an
    # earlier pre-treatment period of a treated region leaves every estimate unchanged
    data = small_panel(STAGGERED, effect=1.0, noise=0.3)
    shocked = small_panel(STAGGERED, effect=1.0, noise=0.3, shock=("s1", 2001, 5.0))
    for agg in ("rgt", "cohort"):
        assert close(run_small(shocked, STAGGERED, agg=agg)[suffix_of(agg)], run_small(data, STAGGERED, agg=agg)[suffix_of(agg)])

    # Common adoption: one regression on region and period effects, in which every pre-treatment period is
    # part of the base. Without weights, a shock of 5 in one of the three pre-treatment periods of one of the
    # three treated regions lowers the ATT by 5 / 9. (More in test_common_adoption.py.)
    data = small_panel(COMMON, effect=1.0, noise=0.3)
    shocked = small_panel(COMMON, effect=1.0, noise=0.3, shock=("s1", 2002, 5.0))
    base = run_small(data, COMMON, weighting="none")
    assert run_small(shocked, COMMON, weighting="none")["agg_att"][0] == pytest.approx(base["agg_att"][0] - 5 / 9)
    assert abs(run_small(shocked, COMMON)["agg_att"][0] - run_small(data, COMMON)["agg_att"][0]) > 0.1

    # Every agg gives that one regression, and a single treatment time applies to every treated region
    for agg in AGGS:
        assert same_table(run_small(data, COMMON, agg=agg, weighting="none"), base)
    assert same_table(table(data, treated_regions=sorted(COMMON), treatment_times=2004, weighting="none", nperm=19), base)


def test_the_jackknife_needs_at_least_two_treated_and_two_control_regions():
    # Cohort 2003 has two treated regions, cohort 2005 one: only cohort 2003 gets a jackknife SE
    cohorts = {"s1": 2003, "s2": 2003, "s3": 2005}
    data = small_panel(cohorts, n_regions=6, effect=1.0, noise=0.3)
    results = run_small(data, cohorts, agg="cohort")
    assert results["jknifese_att_cohort"][0] > 0 and results["jknifese_att_cohort"][1] is pd.NA
    assert results["jknifese_agg_att"][0] > 0

    # With a single control region no jackknife SE or p-value is computed at all
    results = run_small(of_region(data, "s1", "s2", "s3", "s4"), cohorts, agg="cohort")
    assert all_missing(results["jknifese_att_cohort"])
    assert results["jknifese_agg_att"][0] is pd.NA and results["jknifepval_agg_att"][0] is pd.NA


def test_a_control_missing_a_period_is_left_out_of_that_period_only():
    # Control s6 has no observations in 2005: the ATTs for 2005 use the other controls (as if s6 were not in
    # the data) and the ATTs for every other period are unaffected
    data = small_panel(STAGGERED, effect=1.0, noise=0.3)
    gap = data[~((data["region"] == "s6") & (data["year"] == 2005))]
    with_gap, full = run_small(gap, STAGGERED, agg="rgt"), run_small(data, STAGGERED, agg="rgt")
    without_s6 = run_small(data[data["region"] != "s6"], STAGGERED, agg="rgt")
    assert with_gap["region"].equals(full["region"]) and with_gap["t"].equals(full["t"])
    in_2005 = (with_gap["t"].dt.year == 2005).to_numpy()
    assert in_2005.any() and not in_2005.all()
    assert close(with_gap["att_rgt"][in_2005], without_s6["att_rgt"][in_2005])
    assert close(with_gap["att_rgt"][~in_2005], full["att_rgt"][~in_2005])
    assert np.abs(numbers(with_gap["att_rgt"][in_2005]) - numbers(full["att_rgt"][in_2005])).max() > 1e-6

    # Randomization inference needs every region's long difference in every period: it is not performed, and
    # the result says so
    assert all_missing(with_gap["ri_pval_att_rgt"]) and all_missing(with_gap["ri_pval_agg_att"]) and all_missing(with_gap["nperm"])
    assert full["ri_pval_agg_att"][0] > 0
    result = run(gap, treated_regions=["s1", "s2", "s3", "s4"], treatment_times=[2003, 2003, 2005, 2005])
    assert result.specs.nperm is pd.NA
    assert "randomization inference was not performed" in str(result)


def test_without_never_treated_regions_the_not_yet_treated_are_the_only_controls():
    # Every region is eventually treated (2003 or 2005). With notyet = True the regions treated in 2005 are
    # controls for the 2003 cohort in 2003 and 2004; later periods, and the 2005 cohort, have no controls and
    # no ATT.
    data = small_panel(STAGGERED, n_regions=4, effect=1.0, noise=0.3)
    notyet = run_small(data, STAGGERED, agg="rgt", notyet=True)
    assert [(r, t.year) for r, t in zip(notyet["region"], notyet["t"])] == [(r, y) for r in ("s1", "s2") for y in (2003, 2004)]

    # The same ATT(r,t)'s from the long differences of the data up to 2004, where s3 and s4 are never treated
    # (didint() itself would treat that as common adoption)
    early = data[data["year"] <= 2004]
    lambda_df, _, fit = first_stage_of(early, "int", [])
    diff_df, _ = long_differences(early, lambda_df, fit.cells, ["s1", "s2"], [2003, 2003])
    att_rt = est.build_att_rt(diff_df, "both", "hc1")
    assert att_rt["region"].tolist() == notyet["region"].tolist() and att_rt["t"].tolist() == [date(t.year, 1, 1) for t in notyet["t"]]
    assert close(notyet["att_rgt"], att_rt["att"])
    n_t = att_rt["n_t"].to_numpy()
    assert notyet["agg_att"][0] == pytest.approx(np.sum(n_t * numbers(att_rt["att"])) / n_t.sum())
