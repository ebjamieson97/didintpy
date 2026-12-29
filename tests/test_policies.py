"""Policies and the policy aggregations."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hand_built import Y, lambda_of, run_construct_diff_df
from helpers import *

from didintpy import DiDIntError


def policy_table(data=PANEL, **kwargs):
    return table(data, nperm=29, **kwargs)


@pytest.mark.parametrize("use_pre_controls", [False, True])
@pytest.mark.parametrize("policy_agg, agg", [("policy_cohort", "cohort"), ("policy_gt", "simple"), ("policy_calendar", "calendar"),
                                             ("policy_time", "time")])
def test_with_a_single_policy_the_policy_aggregations_equal_their_counterparts(policy_agg, agg, use_pre_controls):
    # Without policy arguments there is one policy, so policy_cohort = cohort and so on, and the policy's ATT
    # equals the aggregate ATT, with the same inference
    for weighting in ("both", "none"):
        with_policy = policy_table(agg=policy_agg, weighting=weighting, use_pre_controls=use_pre_controls)
        without = policy_table(agg=agg, weighting=weighting, use_pre_controls=use_pre_controls)
        assert set(with_policy["policy"]) == {"1"}
        suffix = suffix_of(agg)
        for column in [suffix, *est.inference_columns(suffix)]:
            assert close(with_policy[column], without[column])
        for policy_column, column in zip(["att_p", *est.inference_columns("att_p")], ["agg_att", *est.inference_columns("agg_att")]):
            assert close(with_policy[policy_column], without[column])
        assert "agg_att" not in with_policy


def test_pvar_and_treated_policies_give_the_same_results():
    label = dict(zip(TREATED, POLICIES))
    panel = PANEL.assign(policy_string=PANEL["region"].map(label).fillna(""),     # "" for never-treated regions
                         policy_number=PANEL["region"].map(label).map({"A": 1, "B": 2}).fillna(0).astype(int))
    by_vector = policy_table(agg="policy_cohort", treated_policies=POLICIES)
    assert same_table(by_vector, policy_table(panel, agg="policy_cohort", pvar="policy_string"))
    by_number = policy_table(panel, agg="policy_cohort", pvar="policy_number")
    assert by_number["policy"].tolist() == by_vector["policy"].map({"A": "1", "B": "2"}).tolist()
    assert close(by_number["att_p"], by_vector["att_p"])

    # Controls do not depend on policy, so a non-policy aggregation ignores the policies
    for notyet in (False, True):
        assert same_table(policy_table(agg="rgt", treated_policies=POLICIES, notyet=notyet), policy_table(agg="rgt", notyet=notyet))


@pytest.mark.parametrize("use_pre_controls, controls", [(False, ["C", "D"]), (True, ["B", "C", "D"])])
def test_a_not_yet_treated_region_of_another_policy_is_a_control(use_pre_controls, controls):
    # Hand-built design: A treated 2005 (policy p1), B treated 2007 (policy p2), C and D never treated. For A
    # in 2005 and 2006, B is not yet treated.
    diff_df, _ = run_construct_diff_df(use_pre_controls)
    att_rt = est.build_att_rt(diff_df, "none", "hc1", policies={"A": "p1", "B": "p2"})
    of_a = att_rt[att_rt["region"] == "A"].set_index("t")
    assert of_a["policy"][Y(2005)] == "p1" and of_a["n_controls"][Y(2005)] == len(controls)
    change = {r: lambda_of(r, Y(2005)) - lambda_of(r, Y(2004)) for r in "ABCD"}
    assert of_a["att"][Y(2005)] == pytest.approx(change["A"] - np.mean([change[c] for c in controls]), abs=1e-10)
    # Once B is treated (2007 on) it is no longer a control for A
    assert of_a["n_controls"][Y(2007)] == 2


@pytest.mark.parametrize("policy_weighting", POLICY_WEIGHTINGS)
def test_each_policys_att_and_the_pooled_att(policy_weighting):
    # With weighting = "both", ATT_p is the n_t-weighted mean of the policy's ATT(r,t)'s, whatever the aggregation
    rgt = policy_table(agg="rgt")
    n_t = np.array([len(cell_rows(PANEL, r, t.year)) for r, t in zip(rgt["region"], rgt["t"])])
    policy = rgt["region"].map(dict(zip(TREATED, POLICIES))).to_numpy()
    att = numbers(rgt["att_rgt"])
    expected = [np.average(att[policy == p], weights=n_t[policy == p]) for p in "AB"]
    omega = np.array({"equal": [1, 1], "treated_obs": [n_t[policy == p].sum() for p in "AB"],
                      "treated_cells": [(policy == p).sum() for p in "AB"], "treated_regions": [3, 2]}[policy_weighting], dtype=float)
    omega /= omega.sum()
    for agg in POLICY_AGGS:
        results = policy_table(agg=agg, treated_policies=POLICIES, combine_policies=True, policy_weighting=policy_weighting)
        first_rows = [results["policy"].tolist().index(p) for p in "AB"]
        assert close(results["att_p"][first_rows], expected) and close(results["policy_weights"][first_rows], omega)
        assert results["att_pool"][0] == pytest.approx(omega @ expected)
        # HC SE of the pool: the weighted regression of the two ATT_p's on a constant (one degree of freedom)
        regression = est.final_regression_results(np.ones((2, 1)), np.array(expected), W=omega, hc="hc1")
        assert results["se_att_pool"][0] == pytest.approx(regression.se)
        assert results["jknifese_att_pool"][0] > 0 and results["ri_pval_att_pool"][0] > 0


def test_combine_policies():
    # No pooled columns without combine_policies
    results = policy_table(agg="policy_cohort", treated_policies=POLICIES)
    assert not any("pool" in column or column == "policy_weights" for column in results)
    # With a non-policy aggregation, combine_policies has nothing to pool and is ignored
    assert same_table(policy_table(agg="cohort", treated_policies=POLICIES, combine_policies=True, policy_weighting="treated_obs"),
                      policy_table(agg="cohort"))
    # With a policy aggregation but no policies there is one policy, and the pool is that policy's ATT
    single = policy_table(agg="policy_cohort", combine_policies=True)
    assert single["att_pool"][0] == pytest.approx(single["att_p"][0])


def test_policy_argument_checks():
    label = dict(zip(TREATED, POLICIES))
    panel = PANEL.assign(policy=PANEL["region"].map(label).fillna(""), gvar=PANEL["region"].map(COHORTS))
    from_gvar = dict(gvar="gvar", treated_regions=None, treatment_times=None)

    def fails(message, data=panel, **kwargs):
        with pytest.raises(DiDIntError, match=message):
            policy_table(data, **{"agg": "policy", **kwargs})

    fails("'policy_weighting' only applies", treated_policies=POLICIES, policy_weighting="treated_obs")
    fails("'policy_weighting' must be one of", combine_policies=True, policy_weighting="inverse_variance")
    fails("either 'pvar' or 'treated_policies'", pvar="policy", treated_policies=POLICIES)
    fails("cannot be used with 'gvar'", treated_policies=POLICIES, **from_gvar)
    fails("same length", treated_policies=["A", "B"])
    fails("Every treated region needs a policy", treated_policies=["A", "A", "", "B", "A"])
    inconsistent = panel.copy()
    inconsistent.loc[inconsistent.index[inconsistent["region"] == "s01"][0], "policy"] = "B"
    fails("not constant within region", inconsistent, pvar="policy")
    fails("No policy found", panel.assign(policy=panel["policy"].where(panel["region"] != "s03", "")), pvar="policy")

    # gvar with pvar works and matches the lists
    assert close(policy_table(panel, agg="policy", pvar="policy", **from_gvar)["att_p"],
                 policy_table(agg="policy", treated_policies=POLICIES)["att_p"])


def test_the_draws_permute_the_joint_labels():
    # Draws are distinct, exclude the observed assignment, and keep the count of every joint (treatment time,
    # policy) label, so a region's policy moves with its treatment time
    import random

    regions = TREATED + CONTROLS
    L_observed, P_observed = engine.assignment_row(regions, {r: Y(g) for r, g in COHORTS.items()}, dict(zip(TREATED, POLICIES)),
                                                   {"A": 1, "B": 2})
    L, P, exact = engine.ri_assignment_draws(L_observed, P_observed, 200, random.Random(20260116))
    observed = list(zip(L_observed.tolist(), P_observed.tolist()))
    draws = [tuple(zip(l_row, p_row)) for l_row, p_row in zip(L.tolist(), P.tolist())]
    assert not exact and len(draws) == 200 and len(set(draws)) == 200
    assert tuple(observed) not in draws
    assert all(sorted(draw) == sorted(observed) for draw in draws)


@pytest.mark.parametrize("policy_weighting", POLICY_WEIGHTINGS)
@pytest.mark.parametrize("weighting", ["both", "none"])
@pytest.mark.parametrize("use_pre_controls", [False, True])
def test_the_batched_engine_reproduces_the_policy_estimates(use_pre_controls, weighting, policy_weighting):
    # On the hand-built design (more engine tests are in test_engine.py)
    policies = {"A": "p1", "B": "p2"}
    diff_df, ri_diff_df = run_construct_diff_df(use_pre_controls)
    long_diffs = pd.concat([diff_df, ri_diff_df], ignore_index=True)
    regions = long_diffs["region"].unique().tolist()
    att_rt = est.build_att_rt(diff_df, weighting, "hc1", policies=policies)
    data = engine.build_engine(long_diffs, est.att_rt_cells(att_rt), regions, weighting)
    L, P = engine.assignment_row(regions, {"A": date(2005, 1, 1), "B": date(2007, 1, 1)}, policies, {"p1": 1, "p2": 2})
    for agg in POLICY_AGGS:
        results = est.sub_aggregate_results(att_rt, agg, weighting, "hc1", pooled=True)
        results = est.policy_att_results(results, att_rt, agg, weighting, "hc1", est.PolicyOptions(policies, True, policy_weighting))
        estimates = engine.engine_estimates(data, results, agg, weighting, use_pre_controls, L[None, :], P[None, :],
                                            policy_names=["p1", "p2"], policy_weighting=policy_weighting)
        assert close(estimates.sub[0], results[suffix_of(agg)])
        assert close(estimates.att_p[0], [results["att_p"][results["policy"].index(p)] for p in ("p1", "p2")])
        assert close(estimates.top, results["att_pool"][:1])


def test_the_jackknife_needs_two_treated_regions_per_policy():
    # Policy B has a single treated region (s05): no jackknife SE for its ATT, but the other policy's ATT and
    # the pooled ATT still get one
    results = policy_table(agg="policy_cohort", treated_policies=["A", "A", "A", "A", "B"], combine_policies=True)
    first_rows = results.drop_duplicates("policy").set_index("policy")["jknifese_att_p"]
    assert first_rows["A"] > 0 and first_rows["B"] is pd.NA
    assert results["jknifese_att_pool"][0] > 0


# Data in which removing one region leaves the ATT of policy B undefined
# Staggered: in 2003, the period before s01 is treated, only s01 and s05 are observed, so s05 (policy B as well,
# treated in 2007) is the only control of s01, and the only other treated region of B
GAPS_STAGGERED = PANEL[(PANEL["region"] != "s02") & ((PANEL["year"] != 2003) | PANEL["region"].isin(["s01", "s05"]))]
# Common adoption: s01 and s02 (B) are observed in 2001 and 2008, which only s06 and s07 together connect
GAPS_YEARS = {"s01": [2001, 2008], "s02": [2001, 2008], "s06": [2001, 2006], "s07": [2006, 2008],
              **dict.fromkeys(["s03", "s04", "s08", "s09", "s10"], [2002, 2007])}
GAPS_COMMON = PANEL[[year in GAPS_YEARS.get(region, []) for region, year in zip(PANEL["region"], PANEL["year"])]]


@pytest.mark.parametrize("truejack", [False, True])
@pytest.mark.parametrize("agg", ["policy", "policy_gt", "policy_cohort", "policy_calendar", "policy_time"])
def test_no_jackknife_se_for_a_policy_whose_att_needs_a_certain_region(agg, truejack):
    options = dict(agg=agg, treated_policies=["B", "A", "A", "B"], combine_policies=True, truejack=truejack, ccc="hom")
    staggered = policy_table(GAPS_STAGGERED, treated_regions=["s01", "s03", "s04", "s05"], treatment_times=[2004, 2006, 2006, 2007],
                             notyet=True, **options)
    common = policy_table(GAPS_COMMON, treated_regions=["s01", "s03", "s04", "s02"], treatment_times=2005, freq="year", **options)
    for results in (staggered, common):
        first_rows = results.drop_duplicates("policy").set_index("policy")
        assert np.isfinite(first_rows["att_p"]["B"])
        assert first_rows["jknifese_att_p"]["B"] is pd.NA and first_rows["jknifepval_att_p"]["B"] is pd.NA
        assert first_rows["jknifese_att_p"]["A"] > 0 and results["jknifese_att_pool"][0] > 0
