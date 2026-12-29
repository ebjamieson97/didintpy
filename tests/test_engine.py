"""The batched engine behind the jackknife and the randomization inference, the draws and the RI p-values."""

import itertools
import math
import random
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import *
from loop_reference import Loops

from didintpy import DiDIntError

OBSERVED = {r: date(g, 1, 1) for r, g in COHORTS.items()}
POLICY_OF = dict(zip(TREATED, POLICIES))
CODE = {"A": 1, "B": 2}


def labels_for(agg, policies):
    # The policy aggregations use the policies, every other aggregation the single default policy
    return policies if est.is_policy_agg(agg) else dict.fromkeys(policies, "1")


def policy_names(agg):
    return ["A", "B"] if est.is_policy_agg(agg) else ["1"]


class Stage:
    """The first stage of one specification, as didint() computes it (it does not depend on the treatment assignment)."""

    def __init__(self, ccc, covariates):
        self.lambda_df, _, fit = quietly(first_stage_of, PANEL, ccc, COVARIATES if covariates else [])
        self.cells = fit.cells
        self.fit = fit if ccc == "int" and covariates else None
        self.dates, self.time_to_index = dates_of(PANEL)

    def second_stage(self, times, policies, agg, weighting, use_pre_controls, policy_weighting="equal"):
        """The regression-based second stage for an assignment (treated region: treatment time and policy), the path didint()
        uses for its estimates: the long differences, the ATT(r,t)'s and the results."""
        treated, labels = sorted(times), labels_for(agg, policies)
        diff_df, ri_diff_df = est.construct_diff_df(self.lambda_df, self.cells, treated, [times[r] for r in treated], self.time_to_index,
                                                    self.dates, use_pre_controls)
        att_rt = est.build_att_rt(diff_df, weighting, "hc1", integration=self.fit, policies=labels)
        results = est.sub_aggregate_results(att_rt, agg, weighting, "hc1", pooled=est.is_policy_agg(agg))
        if est.is_policy_agg(agg):
            results = est.policy_att_results(results, att_rt, agg, weighting, "hc1", est.PolicyOptions(labels, True, policy_weighting))
        else:
            results = est.aggregate_att(results, agg, weighting, "hc1")
        return results, att_rt, diff_df, pd.concat([diff_df, ri_diff_df], ignore_index=True)

    def engine(self, long_diffs, att_rt, weighting):
        return engine.build_engine(long_diffs, est.att_rt_cells(att_rt), long_diffs["region"].unique().tolist(), weighting,
                                   integration=self.fit)


def engine_at(data, results, times, policies, agg, weighting, use_pre_controls, policy_weighting="equal"):
    # The engine at one assignment, with its sub-aggregates in the order of the rows of `results`
    names = policy_names(agg)
    L, P = engine.assignment_row(data.regions, times, labels_for(agg, policies), {name: i for i, name in enumerate(names, start=1)})
    return engine.engine_estimates(data, results, agg, weighting, use_pre_controls, L[None, :], P[None, :], policy_names=names,
                                   policy_weighting=policy_weighting)


def reproduces(estimates, results, agg):
    # Whether the engine's estimates are those of the regression-based results
    if not close(estimates.sub[0], results[suffix_of(agg)]):
        return False
    if not est.is_policy_agg(agg):
        return close(estimates.top, results["agg_att"][:1])
    att_p = [results["att_p"][results["policy"].index(p)] for p in "AB"]
    return close(estimates.att_p[0], att_p) and close(estimates.top, results["att_pool"][:1])


@pytest.mark.parametrize("ccc, covariates", [("int", False), ("int", True), ("hom", True), ("time", True)])
def test_the_engine_reproduces_every_observed_estimate(ccc, covariates):
    stage = Stage(ccc, covariates)
    cases = [(agg, "equal") for agg in AGGS] + list(itertools.product(POLICY_AGGS, POLICY_WEIGHTINGS))
    for use_pre_controls, weighting in itertools.product([False, True], WEIGHTINGS):
        for agg, policy_weighting in cases:
            arguments = agg, weighting, use_pre_controls, policy_weighting
            results, att_rt, _, long_diffs = stage.second_stage(OBSERVED, POLICY_OF, *arguments)
            data = stage.engine(long_diffs, att_rt, weighting)
            assert reproduces(engine_at(data, results, OBSERVED, POLICY_OF, *arguments), results, agg), arguments


@pytest.mark.parametrize("use_pre_controls", [False, True])
@pytest.mark.parametrize("covariates", [False, True])
def test_the_engine_matches_a_rebuilt_table_and_the_loops_on_random_draws(covariates, use_pre_controls):
    # For random assignments, the engine built from the observed assignment gives (a) what the regression-based
    # second stage gives when it is rebuilt for the drawn assignment, and (b) what plain loops give
    stage = Stage("int", covariates)
    for weighting in WEIGHTINGS:
        _, att_rt, _, long_diffs = stage.second_stage(OBSERVED, POLICY_OF, "rgt", weighting, use_pre_controls)
        data = stage.engine(long_diffs, att_rt, weighting)
        loops = Loops(long_diffs, est.att_rt_cells(att_rt), data.regions, weighting, use_pre_controls, stage.fit)
        L_observed, P_observed = engine.assignment_row(data.regions, OBSERVED, POLICY_OF, CODE)
        L, P, exact = engine.ri_assignment_draws(L_observed, P_observed, 6, random.Random(20260501))
        assert not exact and L.shape == (6, len(data.regions))
        for l_row, p_row in zip(L.tolist(), P.tolist()):
            times = {r: date.fromordinal(code) for r, code in zip(data.regions, l_row) if code != engine.NEVER_TREATED}
            policies = {r: "AB"[code - 1] for r, code in zip(data.regions, p_row) if code > 0}
            for agg in AGGS + POLICY_AGGS:
                policy_weighting = {"policy_cohort": "treated_regions", "policy_time": "treated_cells"}.get(agg, "treated_obs")
                arguments = agg, weighting, use_pre_controls, policy_weighting
                results, *_ = stage.second_stage(times, policies, *arguments)
                estimates = engine_at(data, results, times, policies, *arguments)
                assert reproduces(estimates, results, agg)

                rows = loops.att_rts(times, labels_for(agg, policies))
                sub = loops.sub_aggregates(rows, agg)
                keys = [est.result_key(results, i, agg) for i in range(len(results["nperm"]))]
                assert close(estimates.sub[0], [sub[key][0] for key in keys])
                if est.is_policy_agg(agg):
                    att_p, pooled = loops.policy_aggregates(sub, rows, "AB", policy_weighting)
                    assert close(estimates.att_p[0], att_p) and close(estimates.top, [pooled])
                else:
                    assert close(estimates.top, [loops.aggregate(sub.values())])


@pytest.mark.parametrize("ccc, covariates", [("int", True), ("region", True), ("int", False)])
def test_the_batched_jackknife_equals_the_delete_one_loops(ccc, covariates):
    # Row h of the engine is the estimate without region h
    stage = Stage(ccc, covariates)
    for use_pre_controls, weighting, agg in itertools.product([False, True], ["both", "none"], AGGS + POLICY_AGGS):
        results, att_rt, diff_df, _ = stage.second_stage(OBSERVED, POLICY_OF, agg, weighting, use_pre_controls, "treated_obs")
        data = stage.engine(diff_df, att_rt, weighting)
        names, labels, R = policy_names(agg), labels_for(agg, POLICY_OF), len(data.regions)
        L, P = engine.assignment_row(data.regions, OBSERVED, labels, {name: i for i, name in enumerate(names, start=1)})
        estimates = engine.engine_estimates(data, results, agg, weighting, use_pre_controls, np.tile(L, (R, 1)), np.tile(P, (R, 1)),
                                            active=~np.eye(R, dtype=bool), policy_names=names, policy_weighting="treated_obs")
        loops = Loops(diff_df, est.att_rt_cells(att_rt), data.regions, weighting, use_pre_controls, stage.fit)
        keys = [est.result_key(results, i, agg) for i in range(len(results["nperm"]))]
        for h, without in enumerate(data.regions):
            rows = loops.att_rts({r: g for r, g in OBSERVED.items() if r != without}, labels, without)
            sub = loops.sub_aggregates(rows, agg)
            assert close(estimates.sub[h], [sub[key][0] if key in sub else math.nan for key in keys])
            if est.is_policy_agg(agg):
                att_p, pooled = loops.policy_aggregates(sub, rows, names, "treated_obs")
                assert close(estimates.att_p[h], att_p) and close(estimates.top[h:h + 1], [pooled])
            else:
                assert close(estimates.top[h:h + 1], [loops.aggregate(sub.values())])


def test_ranking_and_unranking_arrangements():
    # Counts (3, 1, 1): 5!/3! = 20 arrangements, numbered in lexicographic order
    counts = [3, 1, 1]
    assert engine.n_arrangements(counts) == 20
    arrangements = [engine.unrank_arrangement(k, counts) for k in range(20)]
    assert arrangements == sorted(map(list, set(itertools.permutations([0, 0, 0, 1, 2]))))
    assert [engine.rank_arrangement(a, counts) for a in arrangements] == list(range(20))

    # Numbers of arrangements beyond the range of 64-bit integers
    counts = [30, 10, 6, 4]
    total = engine.n_arrangements(counts)
    f = math.factorial
    assert total == f(50) // (f(30) * f(10) * f(6) * f(4)) > 2**63
    for k in (0, total // 3, total - 1):
        arrangement = engine.unrank_arrangement(k, counts)
        assert [arrangement.count(j) for j in range(4)] == counts and engine.rank_arrangement(arrangement, counts) == k


def test_floyd_sampling():
    # Distinct integers in range; drawing all of them returns every integer once
    generator = random.Random(7)
    sample = engine.floyd_sample(1000, 50, generator)
    assert len(set(sample)) == 50 and all(0 <= number < 1000 for number in sample)
    assert sorted(engine.floyd_sample(12, 12, generator)) == list(range(12))
    # Each of the 6 pairs from 0, 1, 2, 3 is drawn about equally often
    pairs = Counter(frozenset(engine.floyd_sample(4, 2, generator)) for _ in range(6000))
    assert len(pairs) == 6 and all(850 <= count <= 1150 for count in pairs.values())


def test_exact_enumeration_and_distinct_samples_of_the_joint_labels():
    def draws(L_observed, P_observed, nperm):
        L, P, exact = engine.ri_assignment_draws(np.array(L_observed), np.array(P_observed), nperm, random.Random(1))
        return [tuple(zip(l_row, p_row)) for l_row, p_row in zip(L.tolist(), P.tolist())], exact

    # Five regions; region 1 treated in period 10 with policy 1, region 2 in period 20 with policy 2: 5!/3! = 20
    # arrangements, 19 alternatives
    observed = tuple(zip([10, 20, 0, 0, 0], [1, 2, 0, 0, 0]))
    rows, exact = draws([10, 20, 0, 0, 0], [1, 2, 0, 0, 0], 100)
    assert exact and set(rows) == set(itertools.permutations(observed)) - {observed} and len(rows) == 19
    # Exactly as many alternatives as nperm are still enumerated; one fewer is sampled
    assert draws([10, 20, 0, 0, 0], [1, 2, 0, 0, 0], 19)[1]
    rows, exact = draws([10, 20, 0, 0, 0], [1, 2, 0, 0, 0], 18)
    assert not exact and len(set(rows)) == 18 and observed not in rows
    # A policy never separates from its treatment time: two regions share period 10 but differ in policy, so
    # there are 4!/2! = 12 arrangements rather than 4!/(2! 2!) = 6
    rows, exact = draws([10, 10, 0, 0], [1, 2, 0, 0], 100)
    assert exact and len(rows) == 11 and all(sorted(row) == [(0, 0), (0, 0), (10, 1), (10, 2)] for row in rows)


def test_the_draws_are_uniform():
    # 10 alternatives, 3 drawn at a time: every alternative is drawn about equally often
    counts = Counter()
    generator = random.Random(3)
    for _ in range(3000):
        L, _, _ = engine.ri_assignment_draws(np.array([5, 5, 0, 0, 0]), np.array([1, 1, 0, 0, 0]), 3, generator)
        counts.update(map(tuple, L.tolist()))
    assert len(counts) == 9 and all(850 <= count <= 1150 for count in counts.values())


def test_kernel_smoothed_pvalue():
    placebos = np.array([-0.21, 0.05, 0.33, -0.12, 0.47, -0.38, 0.09, 0.26, -0.02, 0.15, -0.29, 0.41, -0.07])
    assert est.ri_pvalue_kernel(placebos, 0.44) == pytest.approx(0.1412, abs=5e-5)
    assert est.ri_pvalue(placebos, 0.44) == pytest.approx(2 / 14)
    # The smoothed p-value moves smoothly with T, where the ordinary one jumps
    smoothed = [est.ri_pvalue_kernel(placebos, T) for T in (0.40, 0.42, 0.44, 0.46, 0.48, 0.50)]
    assert close(smoothed, [0.191, 0.165, 0.141, 0.120, 0.100, 0.083], atol=5e-4)
    assert est.ri_pvalue_kernel(placebos, -0.44) == est.ri_pvalue_kernel(placebos, 0.44)
    assert est.ri_pvalue_kernel(np.append(placebos, np.nan), 0.44) == est.ri_pvalue_kernel(placebos, 0.44)

    # Fallbacks to the ordinary p-value, ties counted as hits: a single placebo, or placebos without any spread
    assert est.ri_pvalue_kernel(np.array([0.3]), 0.3) == (1 + 1) / (1 + 1)
    assert est.ri_pvalue_kernel(np.full(3, 0.3), 0.1 + 0.2) == (1 + 3) / (3 + 1)
    assert est.ri_pvalue_kernel(np.full(3, 0.3), 0.5) == (1 + 0) / (3 + 1)
    assert est.ri_pvalue_kernel(np.array([np.nan]), 0.3) is pd.NA


@pytest.mark.parametrize("agg", ["region", "rgt"])
@pytest.mark.parametrize("weighting", ["both", "none"])
@pytest.mark.parametrize("use_pre_controls", [False, True])
def test_region_level_statistics_match_the_loops_with_the_same_stand_ins(use_pre_controls, weighting, agg):
    stage = Stage("int", False)
    results, att_rt, _, long_diffs = stage.second_stage(OBSERVED, POLICY_OF, agg, weighting, use_pre_controls)
    data = stage.engine(long_diffs, att_rt, weighting)
    L_observed, P_observed = engine.assignment_row(data.regions, OBSERVED, dict.fromkeys(TREATED, "1"), {"1": 1})
    L, _, _ = engine.ri_assignment_draws(L_observed, P_observed, 30, random.Random(99))

    # Stand-ins: one region per draw and treated region, among the regions the draw gives its cohort
    treated = list(dict.fromkeys(results["region"]))
    cohorts = [engine.period_code(OBSERVED[r]) for r in treated]
    picks = engine.draw_stand_ins(L, np.ones(L.shape, dtype=bool), cohorts, random.Random(5))
    assert (np.take_along_axis(L, picks, axis=1) == cohorts).all() and len(set(picks[:, 0])) > 1

    arguments = data, results, agg, weighting, use_pre_controls, L, OBSERVED
    estimates = engine.region_level_ri_estimates(*arguments, random.Random(5), picks=picks)
    loops = Loops(long_diffs, est.att_rt_cells(att_rt), data.regions, weighting, use_pre_controls)
    keys = [est.result_key(results, i, agg) for i in range(len(results["nperm"]))]
    for b, l_row in enumerate(L.tolist()):
        times = {r: date.fromordinal(code) for r, code in zip(data.regions, l_row) if code != engine.NEVER_TREATED}
        rows = loops.att_rts(times, dict.fromkeys(times, "1"))
        stand_ins = {r: data.regions[pick] for r, pick in zip(treated, picks[b])}
        statistics, aggregate = loops.region_level_draw(rows, keys, OBSERVED, agg, stand_ins)
        assert close(estimates.sub[b], statistics) and close(estimates.top[b:b + 1], [aggregate])

    # Drawing the stand-ins inside gives the same result as passing the same draws in
    same_draws = engine.region_level_ri_estimates(*arguments, random.Random(5))
    assert np.array_equal(same_draws.sub, estimates.sub, equal_nan=True) and np.array_equal(same_draws.top, estimates.top, equal_nan=True)


def ri_pvalue_of(data, cohorts, column="ri_pval_agg_att", **kwargs):
    return run_small(data, cohorts, **{"nperm": 999, **kwargs})[column][0]


@pytest.mark.parametrize("notyet", [False, True])
def test_exact_randomization_inference_and_kernel_smoothing(notyet):
    # Six regions, one treated: 5 alternatives, all enumerated. With the default ri_kernel_cutoff (99) the
    # p-value is the kernel formula applied to the estimates obtained by treating each of the other regions
    # instead (through didint() itself).
    observed_cohort = {"s1": 2004}
    data = small_panel(observed_cohort, n_regions=6, effect=1.0, noise=0.6)
    exact = run_small(data, observed_cohort, nperm=999, notyet=notyet)
    assert exact["nperm"][0] == 5
    observed = exact["agg_att"][0]
    placebos = np.array([run_small(data, {f"s{i}": 2004}, nperm=2, notyet=notyet)["agg_att"][0] for i in range(2, 7)])
    smoothed, ordinary = est.ri_pvalue_kernel(placebos, observed), est.ri_pvalue(placebos, observed)
    assert exact["ri_pval_agg_att"][0] == pytest.approx(smoothed, abs=1e-10)
    # Exact inference does not depend on the seed or on asking for more permutations
    assert ri_pvalue_of(data, observed_cohort, nperm=50, seed=99, notyet=notyet) == pytest.approx(smoothed, abs=1e-12)

    # Smoothing applies when fewer than ri_kernel_cutoff alternatives are used (here 5), and None, False and 0
    # turn it off: then the ordinary p-value
    assert ri_pvalue_of(data, observed_cohort, ri_kernel_cutoff=6, notyet=notyet) == pytest.approx(smoothed, abs=1e-10)
    for off in (5, 0, None, False):
        assert ri_pvalue_of(data, observed_cohort, ri_kernel_cutoff=off, notyet=notyet) == pytest.approx(ordinary, abs=1e-12)
    for wrong in (-1, True):
        with pytest.raises(DiDIntError, match="ri_kernel_cutoff"):
            ri_pvalue_of(data, observed_cohort, ri_kernel_cutoff=wrong)

    # Fewer permutations than alternatives (a sample of 3 of the 5) are smoothed too, unless smoothing is off:
    # then the p-value is on the grid 1/(nperm + 1)
    grid = [0.25, 0.5, 0.75, 1.0]
    assert min(abs(ri_pvalue_of(data, observed_cohort, nperm=3) - p) for p in grid) > 1e-8
    assert ri_pvalue_of(data, observed_cohort, nperm=3, ri_kernel_cutoff=False) in grid


def test_exact_randomization_inference_with_many_alternatives():
    # Eight regions, three treated in one period: 56 assignments, 55 alternatives. The estimates under every
    # assignment, by running didint() on each; the first is the observed one (s1-s3).
    common = {"s1": 2004, "s2": 2004, "s3": 2004}
    data = small_panel(common, effect=1.0, noise=0.6)
    estimates = np.array([run_small(data, dict.fromkeys(treated, 2004), nperm=2)["agg_att"][0]
                          for treated in itertools.combinations([f"s{i}" for i in range(1, 9)], 3)])
    observed, placebos = estimates[0], estimates[1:]
    results = run_small(data, common, nperm=999, ri_kernel_cutoff=55)
    assert results["nperm"][0] == 55 and results["agg_att"][0] == pytest.approx(observed)
    # As many alternatives as the cutoff: the ordinary p-value, the rank of |observed| among all 56
    assert results["ri_pval_agg_att"][0] == pytest.approx(np.sum(np.abs(estimates) >= abs(observed) * (1 - 1e-8)) / 56)
    # Fewer than the cutoff: the same 55 alternatives are kernel-smoothed
    assert ri_pvalue_of(data, common, ri_kernel_cutoff=56) == pytest.approx(est.ri_pvalue_kernel(placebos, observed), abs=1e-10)


def test_every_level_has_an_ri_pvalue():
    # Eight regions, two treated in each of two periods: 420 assignments and 419 alternatives, all enumerated.
    # The p-values are on the grid 1/420.
    staggered = {"s1": 2004, "s2": 2004, "s3": 2005, "s4": 2005}
    data = small_panel(staggered, effect=1.0, noise=0.6)
    for agg in [*AGGS, "policy_cohort"]:
        results = run_small(data, staggered, agg=agg, nperm=999)
        assert results["nperm"][0] == 419
        top = results["ri_pval_att_p" if agg == "policy_cohort" else "ri_pval_agg_att"][0]
        pvalues = np.append(numbers(results["ri_pval_" + suffix_of(agg)]), top)
        assert np.allclose(pvalues * 420, np.round(pvalues * 420), atol=1e-8) and (pvalues >= 1 / 420).all() and (pvalues <= 1).all()


def test_sampled_pvalues_approach_the_exact_one():
    # 419 alternatives: samples of 200 give p-values scattered around the p-value of the full enumeration
    staggered = {"s1": 2004, "s2": 2004, "s3": 2005, "s4": 2005}
    data = small_panel(staggered, effect=0.05, noise=0.6)
    exact = ri_pvalue_of(data, staggered)
    sampled = [ri_pvalue_of(data, staggered, nperm=200, seed=seed) for seed in range(1, 41)]
    assert 0.05 < exact < 0.95 and len(set(sampled)) > 1
    assert abs(np.mean(sampled) - exact) < 0.02 and max(abs(p - exact) for p in sampled) < 0.15


@pytest.mark.parametrize("agg", ["cohort", "simple"])
def test_more_permutations_than_one_batch(agg):
    # 620 permutations are evaluated in two batches: the p-values equal those from evaluating the same draws at once
    assert est.RI_BATCH_SIZE < 620
    stage = Stage("int", False)
    results, att_rt, _, long_diffs = stage.second_stage(OBSERVED, POLICY_OF, agg, "both", False)
    data = stage.engine(long_diffs, att_rt, "both")
    L_observed, P_observed = engine.assignment_row(data.regions, OBSERVED, dict.fromkeys(TREATED, "1"), {"1": 1})
    L, P, _ = engine.ri_assignment_draws(L_observed, P_observed, 620, random.Random(77))
    estimates = engine.engine_estimates(data, results, agg, "both", False, L, P)
    ours = table(agg=agg, nperm=620, seed=77)
    assert ours["nperm"][0] == 620 and ours["ri_pval_agg_att"][0] == est.ri_pvalue(estimates.top, results["agg_att"][0])
    pvals = [est.ri_pvalue(estimates.sub[:, i], att) for i, att in enumerate(results[suffix_of(agg)])]
    assert close(ours["ri_pval_" + suffix_of(agg)], pvals)


def test_truejack_refits_the_first_stage():
    # Under ccc = "hom" with covariates a deletion changes the other regions' lambdas, so the refit jackknife
    # differs from the fast one; under "int" the argument has no effect
    for agg in ("cohort", "region", "policy_cohort"):
        top = "jknifese_att_p" if agg == "policy_cohort" else "jknifese_agg_att"
        fast, refit = (table(covariates=COVARIATES, ccc="hom", agg=agg, truejack=truejack)[top][0] for truejack in (False, True))
        assert np.isfinite(fast) and abs(refit - fast) > 1e-6
        assert same_table(*(table(covariates=COVARIATES, ccc="int", agg=agg, truejack=truejack) for truejack in (False, True)))

    # The refit jackknife is that of the data without each region in turn, centered at the mean of the
    # delete-one estimates (CV3J)
    def without(region):
        treated = [r for r in TREATED if r != region]
        return table(PANEL[PANEL["region"] != region], treated_regions=treated, treatment_times=[COHORTS[r] for r in treated],
                     covariates=COVARIATES, ccc="hom")["agg_att"][0]

    deleted = np.array([without(region) for region in TREATED + CONTROLS])
    expected = np.sqrt((len(deleted) - 1) / len(deleted) * np.sum((deleted - deleted.mean()) ** 2))
    assert table(covariates=COVARIATES, ccc="hom", truejack=True)["jknifese_agg_att"][0] == pytest.approx(expected, rel=1e-10)
