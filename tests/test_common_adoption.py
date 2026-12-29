"""The second stage under common adoption: one regression of the first-stage estimates on region effects, period effects
and the treatment indicator (the UN-DID paper, Section 5.1).

The reference is a brute-force implementation: a first stage from one dense regression per ccc, second-stage outcomes from
the written-out formulas, and the second stage as a dense weighted regression on dummy variables. Regions s01 to s04 of the
test panel are treated in 2005 here."""

import math
import random

import numpy as np
import pandas as pd
import pytest
from helpers import *

from didintpy import DiDIntError
from didintpy import common_adoption as common

ADOPTERS = ["s01", "s02", "s03", "s04"]
YEAR = 2005
POLICY = ["A", "A", "B", "B"]
REGIONS = TREATED + CONTROLS


def run_common(data=PANEL, *, treated=ADOPTERS, year=YEAR, nperm=199, **kwargs):
    return run(data, treated_regions=treated, treatment_times=year, nperm=nperm, **kwargs)


# Brute-force reference


def reference_first_stage(data, ccc, covariates):
    """One row per cell: region, year, lambda, gamma (the cell's slopes), xbar, n, from one dense regression of y on cell
    dummies and the covariate terms of the ccc. Under "int" the regression is run cell by cell instead, so that a covariate
    that does not vary within a cell can be left out of that cell's regression (slope zero)."""
    y, X = data["y"].to_numpy(dtype=float), data[list(covariates)].to_numpy(dtype=float)
    row_cell = data.groupby(["region", "year"]).ngroup().to_numpy()
    cells = data.groupby(["region", "year"]).size().rename("n").reset_index()
    K, p = len(cells), X.shape[1]
    cells["xbar"] = [X[row_cell == k].mean(axis=0) for k in range(K)]
    if ccc == "int":
        lambdas, slopes = np.zeros(K), np.zeros((K, p))
        for k in range(K):
            rows = row_cell == k
            kept = [c for c in range(p) if len(np.unique(X[rows, c])) > 1]
            fit = np.linalg.lstsq(np.column_stack([np.ones(rows.sum()), X[rows][:, kept]]), y[rows], rcond=None)[0]
            lambdas[k], slopes[k, kept] = fit[0], fit[1:]
    else:
        # The blocks that share slopes, for each additive part of the slopes
        region, period = data["region"].to_numpy(), data["year"].to_numpy()
        blocks = {"hom": [np.ones(len(y), dtype=bool)], "region": [region == r for r in np.unique(region)],
                  "time": [period == t for t in np.unique(period)]}
        blocks = blocks["region"] + blocks["time"] if ccc == "add" else blocks[ccc]
        design = np.column_stack([row_cell[:, None] == np.arange(K)] + [X * block[:, None] for block in blocks]).astype(float)
        coefficients = np.linalg.lstsq(design, y, rcond=1e-10)[0]
        lambdas, by_block = coefficients[:K], coefficients[K:].reshape(len(blocks), p)
        slopes = np.array([sum(by_block[b] for b, block in enumerate(blocks) if block[row_cell == k][0]) for k in range(K)])
    return cells.assign(**{"lambda": lambdas, "gamma": list(slopes)})


def reference_outcomes(cells, treated, year, ccc, weighted):
    """Second-stage outcome of every cell. Under "int" the fitted outcome at covariate means of the treated regions'
    post-treatment cells (their own, by period, or pooled); otherwise lambda."""
    if ccc != "int":
        return cells["lambda"].to_numpy()

    def average(rows):
        w = rows["n"].to_numpy(dtype=float) if weighted else np.ones(len(rows))
        return w @ np.stack(rows["xbar"].tolist()) / w.sum()

    treated_post = cells[cells["region"].isin(treated) & (cells["year"] >= year)]
    outcomes = []
    for cell in cells.to_dict("records"):
        if cell["region"] in treated:
            x = cell["xbar"] if cell["year"] >= year else average(treated_post[treated_post["region"] == cell["region"]])
        else:
            x = average(treated_post[treated_post["year"] == cell["year"]] if cell["year"] >= year else treated_post)
        outcomes.append(cell["lambda"] + cell["gamma"] @ x)
    return np.array(outcomes)


def reference(cells, treated, year, ccc, weighted, hc="hc1"):
    """The second stage as a dense weighted regression on region dummies, period dummies and D: att, se, pval."""
    D = cells["region"].isin(treated) & (cells["year"] >= year)
    X = np.column_stack([cells["region"] == r for r in cells["region"].unique()]
                        + [cells["year"] == t for t in np.unique(cells["year"])[1:]] + [D]).astype(float)
    return est.final_regression_results(X, reference_outcomes(cells, treated, year, ccc, weighted),
                                        W=cells["n"].to_numpy(dtype=float) if weighted else None, hc=hc)


def cv3j(estimates):
    # CV3J standard error from delete-one estimates
    estimates = np.array(estimates)
    return np.sqrt((len(estimates) - 1) / len(estimates) * np.sum((estimates - estimates.mean()) ** 2))


def without(cells, *regions):
    return cells[~cells["region"].isin(regions)]


# The estimates


@pytest.mark.parametrize("ccc, covariates", [("int", []), *((ccc, COVARIATES) for ccc in ("int", "hom", "region", "time", "add"))])
def test_the_att_and_its_hc_inference_match_a_dense_regression(ccc, covariates):
    # Regions that miss periods, before and after treatment, among the treated and the controls
    gaps = [("s01", 2002), ("s02", 2007), ("s03", 2005), ("s06", 2001), ("s06", 2008), ("s09", 2005), ("s11", 2003)]
    unbalanced = PANEL[[cell not in gaps for cell in zip(PANEL["region"], PANEL["year"])]]
    for data in (PANEL, unbalanced):
        cells = reference_first_stage(data, ccc, covariates)
        for weighting in ("both", "none"):
            for hc in ("hc0", "hc1", "hc2", "hc3", "hc4"):
                expected = reference(cells, ADOPTERS, YEAR, ccc, weighting != "none", hc)
                agg = run_common(data, covariates=covariates, ccc=ccc, weighting=weighting, hc=hc, nperm=2).agg
                assert agg["att"][0] == pytest.approx(expected.att, rel=1e-9) and agg["se"][0] == pytest.approx(expected.se, rel=1e-8)
                assert agg["pval"][0] == pytest.approx(expected.pval, rel=1e-7, abs=1e-12)

    # Every weighting other than "none" gives the regression weighted by the cells' observations
    atts = [run_common(covariates=covariates, ccc=ccc, weighting=weighting, nperm=2).agg["att"][0] for weighting in WEIGHTINGS]
    assert atts[0] == atts[1] == atts[2] != atts[3]


def test_without_covariates_the_weighted_att_is_that_of_the_regression_on_the_observations():
    # With the cells weighted by their numbers of observations, the regression on the first-stage estimates is
    # algebraically the regression of the individual observations on region effects, period effects and the
    # treatment indicator (the UN-DID paper, Section 5.1), whether or not every region is observed in every period
    gaps = [("s01", 2002), ("s02", 2007), ("s06", 2001), ("s09", 2005)]
    for data in (PANEL, PANEL[[cell not in gaps for cell in zip(PANEL["region"], PANEL["year"])]]):
        D = data["region"].isin(ADOPTERS) & (data["year"] >= YEAR)
        X = np.column_stack([data["region"] == r for r in REGIONS] + [data["year"] == t for t in range(2002, 2009)] + [D]).astype(float)
        pooled = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)[0][-1]
        for weighting in ("both", "att", "diff"):
            assert run_common(data, weighting=weighting, nperm=2).agg["att"][0] == pytest.approx(pooled, rel=1e-9)
        assert run_common(data, weighting="none", nperm=2).agg["att"][0] != pytest.approx(pooled, rel=1e-6)


def mean_of_att_rts(cells, treated, controls, year, region_weight=None, period_weight=None):
    """The weighted mean of ATT(r,t)'s with every fitted outcome evaluated at xbar_{r,t} and the average of the
    pre-treatment periods as the base."""
    cell = {(row["region"], row["year"]): row for row in cells.to_dict("records")}
    periods = sorted(cells["year"].unique())
    pre, post = [q for q in periods if q < year], [q for q in periods if q >= year]
    region_weight, period_weight = region_weight or dict.fromkeys([*treated, *controls], 1), period_weight or dict.fromkeys(periods, 1)
    atts, weights = [], []
    for r in treated:
        for t in post:
            def mu(j, q, x=cell[r, t]["xbar"]):
                return cell[j, q]["lambda"] + cell[j, q]["gamma"] @ x

            def change(j, t=t, mu=mu):
                return mu(j, t) - np.average([mu(j, q) for q in pre], weights=[period_weight[q] for q in pre])

            atts.append(change(r) - np.average([change(c) for c in controls], weights=[region_weight[c] for c in controls]))
            weights.append(region_weight[r] * period_weight[t])
    return np.average(atts, weights=weights)


def test_the_att_is_a_mean_of_att_rts_based_on_the_pre_treatment_average():
    controls = [r for r in REGIONS if r not in ADOPTERS]
    for ccc, covariates in [("int", COVARIATES), ("int", []), ("time", COVARIATES)]:
        expected = mean_of_att_rts(reference_first_stage(PANEL, ccc, covariates), ADOPTERS, controls, YEAR)
        assert run_common(covariates=covariates, ccc=ccc, weighting="none", nperm=2).agg["att"][0] == pytest.approx(expected, rel=1e-9)

    # Weights that are a region factor times a period factor: the weighted regression is the weighted mean of
    # ATT(r,t)'s whose bases and control means carry the same weights
    generator = np.random.default_rng(20261207)
    region_factor = dict(zip(["r1", "r2", "r3", "r4", "r5", "r6"], [1, 2, 3, 2, 1, 3]))
    period_factor = dict(zip(range(2001, 2006), [2, 4, 3, 2, 5]))
    data = pd.DataFrame([(r, t) for r, a in region_factor.items() for t, b in period_factor.items() for _ in range(3 * a * b)],
                        columns=["region", "year"])
    data["x1"] = generator.standard_normal(len(data)) + 0.3 * data["region"].map(region_factor)
    data["y"] = (generator.standard_normal(len(data)) + (0.2 + 0.1 * (data["year"] - 2000)) * data["x1"]
                 + 0.5 * (data["region"].isin(["r1", "r2"]) & (data["year"] >= 2004)))
    expected = mean_of_att_rts(reference_first_stage(data, "int", ["x1"]), ["r1", "r2"], ["r3", "r4", "r5", "r6"], 2004,
                               region_factor, period_factor)
    result = run_common(data, treated=["r1", "r2"], year=2004, covariates=["x1"], nperm=2)
    assert result.agg["att"][0] == pytest.approx(expected, rel=1e-9)


def test_agg_is_ignored_except_for_the_policy_aggregations():
    base = run_common(covariates=COVARIATES).table
    assert list(base) == ["agg_att", "se_agg_att", "pval_agg_att", "jknifese_agg_att", "jknifepval_agg_att", "ri_pval_agg_att", "nperm",
                          "adoption", "period", "start_date", "end_date"]
    assert base["adoption"].tolist() == ["common"]
    # (notyet has nothing to add: no region is treated later)
    for kwargs in [*(dict(agg=agg) for agg in AGGS), dict(notyet=True), dict(treated_policies=POLICY)]:
        assert same_table(run_common(covariates=COVARIATES, **kwargs).table, base)

    # A single treated region is common adoption too
    single = run_common(treated=["s02"], covariates=COVARIATES)
    expected = reference(reference_first_stage(PANEL, "int", COVARIATES), ["s02"], YEAR, "int", True)
    assert single.agg["att"][0] == pytest.approx(expected.att, rel=1e-9) and single.specs.adoption == "common"

    # Treatment times given per region, or through gvar, are common adoption when they are equal
    assert same_table(run_common(year=[YEAR] * 4, covariates=COVARIATES).table, base)
    with_gvar = PANEL.assign(g=np.where(PANEL["region"].isin(ADOPTERS), YEAR, 0))
    assert same_table(run(with_gvar, treated_regions=None, treatment_times=None, gvar="g", covariates=COVARIATES, nperm=199).table, base)

    # Two treatment times are staggered adoption
    staggered = run_common(year=[2005, 2005, 2006, 2006], covariates=COVARIATES)
    assert staggered.specs.adoption == "staggered" and len(staggered.sub) == 2


def test_the_result_object():
    result = run_common(covariates=COVARIATES)
    assert (result.specs.adoption, result.specs.agg, result.specs.notyet) == ("common", "none", False)
    assert result.agg["estimate"].tolist() == ["Aggregate ATT"] and np.isfinite(numbers(result.agg.iloc[0, 1:])).all()
    assert len(result.sub) == 0 and list(result.sub) == ["att", "se", "pval", "jknife_se", "jknife_pval", "ri_pval", "weight"]
    assert len(result.att_rt) == 0
    assert list(result.coef()) == [result.agg["att"][0]] and list(result.stderror(type="jackknife")) == [result.agg["jknife_se"][0]]
    assert result.coefnames() == ["Aggregate ATT"] and len(result.coef(level="sub")) == 0 and result.coefnames(level="sub") == []
    text = str(result)
    assert "Adoption:         common" in text and "Aggregation:" not in text and "Sub-aggregate" not in text


# Jackknife


@pytest.mark.parametrize("ccc", ["int", "region", "hom"])
@pytest.mark.parametrize("weighting", ["both", "none"])
def test_the_jackknife_deletes_one_region_at_a_time(ccc, weighting):
    cells = reference_first_stage(PANEL, ccc, COVARIATES)
    delete_one = [reference(without(cells, h), [r for r in ADOPTERS if r != h], YEAR, ccc, weighting != "none").att for h in REGIONS]
    result = run_common(covariates=COVARIATES, ccc=ccc, weighting=weighting, nperm=2)
    assert result.agg["jknife_se"][0] == pytest.approx(cv3j(delete_one), rel=1e-8)


@pytest.mark.parametrize("ccc", ["hom", "time"])
def test_truejack_re_estimates_the_first_stage(ccc):
    delete_one = [reference(reference_first_stage(without(PANEL, h), ccc, COVARIATES), [r for r in ADOPTERS if r != h], YEAR, ccc, True).att
                  for h in REGIONS]
    fast, refit = (run_common(covariates=COVARIATES, ccc=ccc, truejack=truejack, nperm=2).agg for truejack in (False, True))
    assert refit["jknife_se"][0] == pytest.approx(cv3j(delete_one), rel=1e-8)
    assert refit["jknife_se"][0] != fast["jknife_se"][0] and refit["att"][0] == fast["att"][0]


def test_the_jackknife_needs_two_treated_and_two_control_regions():
    messages = warnings_of(didint, "y", "region", "year", PANEL, treated_regions="s01", treatment_times=YEAR, seed=1, nperm=399)
    assert any("Need at least 2 treated regions and 2 control regions" in message for message in messages)
    for result in (run_common(treated="s01"), run_common(of_region(PANEL, *ADOPTERS, "s05"), nperm=2)):
        assert result.agg["jknife_se"][0] is pd.NA and result.agg["jknife_pval"][0] is pd.NA


# Randomization inference


def draws_of(code, nperm):
    # The draws of didint() with seed 1234, for a list with the policy (or 1) of every treated region and 0 otherwise
    code = np.array(code)
    return engine.ri_assignment_draws((code > 0).astype(int), code, nperm, random.Random(1234))[1]


@pytest.mark.parametrize("ccc", ["int", "hom"])
@pytest.mark.parametrize("weighting", ["both", "none"])
def test_randomization_inference_re_estimates_the_regression_for_every_assignment(ccc, weighting):
    cells = reference_first_stage(PANEL, ccc, COVARIATES)
    for nperm, pvalue, kwargs in [(199, est.ri_pvalue, {}), (50, est.ri_pvalue_kernel, {}), (50, est.ri_pvalue, {"ri_kernel_cutoff": 0})]:
        P = draws_of([r in ADOPTERS for r in REGIONS], nperm)
        placebos = np.array([reference(cells, [r for r, d in zip(REGIONS, p) if d], YEAR, ccc, weighting != "none").att for p in P])
        result = run_common(covariates=COVARIATES, ccc=ccc, weighting=weighting, nperm=nperm, **kwargs)
        assert result.agg["ri_pval"][0] == pytest.approx(pvalue(placebos, result.agg["att"][0])) and result.specs.nperm == nperm


def test_exact_and_impossible_randomization_inference():
    # All 494 alternative assignments of four treated regions among twelve are enumerated
    exact = run_common(covariates=COVARIATES, nperm=999)
    assert exact.specs.nperm == math.comb(12, 4) - 1
    assert same_table(exact.table, run_common(covariates=COVARIATES, nperm=999, seed=99).table)

    # A region without data before the treatment time could not be treated: no randomization inference
    no_pre = PANEL[~((PANEL["region"] == "s07") & (PANEL["year"] < YEAR))]
    messages = warnings_of(didint, "y", "region", "year", no_pre, treated_regions=ADOPTERS, treatment_times=YEAR, seed=1, nperm=399)
    assert any("Randomization inference cannot be performed" in message for message in messages)
    result = run_common(no_pre)
    assert result.agg["ri_pval"][0] is pd.NA and result.specs.nperm is pd.NA
    assert np.isfinite(result.agg["att"][0]) and np.isfinite(result.agg["jknife_se"][0])


# Policies


@pytest.mark.parametrize("ccc", ["int", "hom"])
@pytest.mark.parametrize("weighting", ["both", "none"])
def test_policy_aggregations_give_one_regression_per_policy(ccc, weighting):
    cells, weighted = reference_first_stage(PANEL, ccc, COVARIATES), weighting != "none"
    arguments = dict(covariates=COVARIATES, ccc=ccc, weighting=weighting, treated_policies=POLICY)
    result = run_common(agg="policy", **arguments)
    assert (result.specs.agg, result.specs.adoption) == ("policy", "common") and len(result.att_rt) == 0
    assert result.agg["estimate"].tolist() == ["Policy A", "Policy B"]
    for i, (own, other) in enumerate([(ADOPTERS[:2], ADOPTERS[2:]), (ADOPTERS[2:], ADOPTERS[:2])]):
        # The cells of a policy's regression: its treated regions and the controls
        of_policy = without(cells, *other)
        expected = reference(of_policy, own, YEAR, ccc, weighted)
        assert result.agg["att"][i] == pytest.approx(expected.att, rel=1e-9) and result.agg["se"][i] == pytest.approx(expected.se, rel=1e-8)
        assert result.agg["pval"][i] == pytest.approx(expected.pval, rel=1e-7, abs=1e-12)
        # Jackknife: every region is deleted in turn; deleting a treated region of the other policy leaves the
        # estimate unchanged
        delete_one = [reference(without(of_policy, h), [r for r in own if r != h], YEAR, ccc, weighted).att for h in REGIONS]
        assert result.agg["jknife_se"][i] == pytest.approx(cv3j(delete_one), rel=1e-8)

    # Every policy aggregation gives the layout of agg = "policy"
    assert result.table["policy"].tolist() == ["A", "B"] and "att_p" in result.table and "agg_att" not in result.table
    for agg in POLICY_AGGS:
        assert same_table(run_common(agg=agg, **arguments).table, result.table)


def test_the_pooled_att_of_the_policies():
    cells = reference_first_stage(PANEL, "int", COVARIATES)
    policies = {"A": ADOPTERS[:2], "B": ADOPTERS[2:]}
    arguments = dict(covariates=COVARIATES, agg="policy", combine_policies=True)
    post = {p: cells[cells["region"].isin(own) & (cells["year"] >= YEAR)] for p, own in policies.items()}
    omegas = {"equal": [1, 1], "treated_obs": [post[p]["n"].sum() for p in "AB"], "treated_cells": [len(post[p]) for p in "AB"],
              "treated_regions": [2, 2]}
    for policy_weighting, omega in omegas.items():
        agg = run_common(treated_policies=POLICY, policy_weighting=policy_weighting, **arguments).agg
        assert agg["estimate"].tolist() == ["Pooled ATT", "Policy A", "Policy B"]
        assert agg["att"][0] == pytest.approx(np.average(agg["att"][1:], weights=omega), rel=1e-10)
        assert close(agg["policy_weight"][1:], np.array(omega) / sum(omega))
        assert np.isfinite(numbers(agg["jknife_se"])).all() and np.isfinite(numbers(agg["ri_pval"])).all()

    # Randomization inference moves a region's policy with its treatment
    P = draws_of([1, 1, 2, 2] + [0] * 8, 199)

    def placebo(p, code):
        others = [r for r, label in zip(REGIONS, p) if label not in (0, code)]
        return reference(without(cells, *others), [r for r, label in zip(REGIONS, p) if label == code], YEAR, "int", True).att

    placebos = np.array([[placebo(p, code) for code in (1, 2)] for p in P])
    agg = run_common(treated_policies=POLICY, **arguments).agg
    expected = [est.ri_pvalue(t, att) for t, att in zip([placebos.mean(axis=1), *placebos.T], agg["att"])]
    assert close(agg["ri_pval"], expected)

    # A policy with a single treated region has no jackknife standard error; the pooled ATT does
    lone = run_common(treated_policies=["A", "A", "A", "B"], **arguments).agg
    assert lone["jknife_se"][0] > 0 and lone["jknife_se"][1] > 0 and lone["jknife_se"][2] is pd.NA


# Edge case and warnings


@pytest.mark.parametrize("ccc, covariates", [("int", COVARIATES), ("hom", COVARIATES), ("int", [])])
@pytest.mark.parametrize("weighting", ["both", "none"])
def test_two_regions_and_two_periods(ccc, covariates, weighting):
    # One treated region, one control, one period before treatment and one after: the regression fits its four cells
    # exactly, and its ATT is the difference in differences of the lambdas
    data = of_region(PANEL[PANEL["year"].isin([2004, 2005])], "s01", "s05")
    plain, edge = (run_common(data, treated=["s01"], covariates=covariates, ccc=ccc, weighting=weighting, nperm=2, edgecase=edgecase).agg
                   for edgecase in (False, True))
    v = reference_outcomes(reference_first_stage(data, ccc, covariates), ["s01"], YEAR, ccc, True)
    assert plain["att"][0] == pytest.approx((v[1] - v[0]) - (v[3] - v[2]), rel=1e-9)
    assert close(edge["att"], plain["att"])
    assert plain["se"][0] is pd.NA and edge["se"][0] > 0 and edge["pval"][0] is pd.NA

    # The standard error is the one that the same four cells give as an ATT(r,t)
    lambda_df, vcov, fit = first_stage_of(data, ccc, covariates, edgecase=True, treated_regions=["s01"], treatment_times=[YEAR],
                                          common_adoption=True)
    diff_df, _ = long_differences(data, lambda_df, fit.cells, ["s01"], [YEAR])
    att_rt = est.build_att_rt(diff_df, "both", "hc1", vcov, integration=fit if ccc == "int" and covariates else None)
    assert edge["se"][0] == pytest.approx(att_rt["se"][0], rel=1e-10)


def test_warnings():
    def messages(data, **kwargs):
        return warnings_of(didint, "y", "region", "year", data, treated_regions=ADOPTERS, treatment_times=YEAR, seed=1, nperm=399, **kwargs)

    # In the panel itself x2 does not vary in two control cells, (s05, 2008) and (s12, 2006)
    opening = 'Under ccc = "int", the ATT estimate rests on the assumption that some covariates have no effect in '
    message, = messages(PANEL, covariates=COVARIATES)
    assert message.startswith(opening + "2 region-period cells: x2.")

    # A panel without such cells says nothing
    panel = PANEL.astype({"x2": float})
    for region, year in [("s05", 2008), ("s12", 2006)]:
        row = cell_rows(panel, region, year).index[0]
        panel.loc[row, "x2"] = 1 - panel.loc[row, "x2"]
    assert messages(panel, covariates=COVARIATES) == []

    # "int": a covariate that does not vary within one control cell, or within a treated cell before the treatment
    # time, which is evaluated at the region's later means. A treated cell from the treatment time on is evaluated
    # at its own means, so it affects nothing.
    def constant_in(region, year):
        return panel.assign(x2=panel["x2"].where((panel["region"] != region) | (panel["year"] != year), 1.0))

    for region, year in [("s08", 2003), ("s02", 2002)]:
        message, = messages(constant_in(region, year), covariates=COVARIATES)
        assert message.startswith(opening + "1 region-period cell: x2. These covariates do not vary within those cells")
    assert messages(constant_in("s02", 2006), covariates=COVARIATES) == []

    # "add": a covariate that only varies between the cells of one region leaves that region's slope undetermined,
    # and the ATT with it
    in_s01 = PANEL["region"] == "s01"
    message, = messages(PANEL.assign(z=np.where(in_s01, (PANEL["year"] - 2000.0) ** 2, PANEL["x1"])), covariates=["z"], ccc="add")
    assert message.startswith('Under ccc = "add"')
    assert "The ATT estimate is affected: it depends on the solution used. Covariates involved: z." in message
    # A covariate that is constant within a region and over time shifts all of its lambdas alike, which the region
    # effect absorbs: nothing is said
    assert messages(PANEL.assign(z=np.where(in_s01, 3.0, PANEL["x1"])), covariates=["z"], ccc="add") == []


# The regression on region and period effects


def test_the_projection_on_region_and_period_effects():
    generator = np.random.default_rng(7)
    R, T = 9, 6
    W = generator.random((R, T)) + 0.5
    for cell in [(1, 2), (4, 0), (4, 5), (7, 1)]:
        W[cell] = 0
    Y = generator.standard_normal((R, T))
    treated, post = np.arange(R) < 3, np.arange(T) >= 3
    D = np.outer(treated, post).astype(float)
    projection = common.two_way_projection(W)

    # Dense counterpart: one row per cell with weight
    j, t = np.nonzero(W)
    Z = np.column_stack([j[:, None] == np.arange(R), t[:, None] == np.arange(1, T)]).astype(float)
    sw = np.sqrt(W[j, t])[:, None]
    fitted = Z @ np.linalg.lstsq(sw * Z, sw[:, 0] * Y[j, t], rcond=None)[0]
    assert np.allclose(common.fixed_effects_fit(projection, Y)[j, t], fitted)
    assert projection.n_effects == np.linalg.matrix_rank(Z)
    leverage = np.diag(sw * Z @ np.linalg.inv((sw * Z).T @ (sw * Z)) @ (sw * Z).T)
    assert np.allclose(common.fixed_effects_leverage(projection)[j, t], leverage)
    X = np.column_stack([Z, D[j, t]])
    beta = np.linalg.lstsq(sw * X, sw[:, 0] * Y[j, t], rcond=None)[0][-1]
    assert common.second_stage_coefficient(projection, Y, D) == pytest.approx(beta)

    # Two groups of regions and periods that share no cell: each has its own reference period
    W2 = np.kron(np.eye(2), np.ones((3, 3)))
    split = common.two_way_projection(W2)
    assert split.n_effects == 6 + 6 - 2
    Y2 = generator.standard_normal((6, 6))
    for block in (slice(0, 3), slice(3, 6)):
        m = Y2[block, block]
        expected = m.mean(axis=1, keepdims=True) + m.mean(axis=0, keepdims=True) - m.mean()
        assert np.allclose(common.fixed_effects_fit(split, Y2)[block, block], expected)

    # Not identified: no control region, no cell before treatment, or no treated cell
    all_treated, always = np.outer(np.ones(R), post), np.outer(treated, np.ones(T))
    for indicator in (all_treated, always, np.zeros((R, T))):
        assert np.isnan(common.second_stage_coefficient(projection, Y, indicator))

    # The share of the treatment indicator that the region and period effects leave unexplained is far from the
    # tolerance on both sides: rounding error where it is not identified, and still large when the weights differ by
    # a factor of a million
    def unexplained(projection, D):
        residual = D - common.fixed_effects_fit(projection, D)
        return np.sum(projection.W * residual * D) / np.sum(projection.W * D)

    tolerance = common.TREATMENT_IDENTIFICATION_RTOL
    assert abs(unexplained(projection, all_treated)) < tolerance / 100 and abs(unexplained(projection, always)) < tolerance / 100
    for cells in (np.s_[0:3, 0:3], np.s_[3:9, 3:6]):
        uneven = W.copy()
        uneven[cells] *= 1e-6
        assert unexplained(common.two_way_projection(uneven), D) > tolerance * 100


# Plot data


def test_didint_plot():
    # The changes since the period before treatment are not the differences behind the ATT of common adoption: "all"
    # leaves them out, and asking for one by name is an error
    arguments = dict(treated_regions=ADOPTERS, treatment_times=YEAR)
    everything = plot_data(**arguments)
    assert set(everything.specs.plot_types) == {"event", "conditional", "integrated"}
    assert len(everything.conditional2) == len(everything.integrated2) == 0
    assert all(len(getattr(everything, kind)) > 0 for kind in ("conditional", "integrated", "event"))
    for plot_type, name in [("conditional2", "conditional2"), (["integrated", "integrated2"], "integrated2")]:
        with pytest.raises(DiDIntError, match=f'plot_type = "{name}" is not available under common adoption'):
            plot_data(**arguments, plot_type=plot_type)
    assert same_plot(plot_data(**arguments, plot_type=["event", "conditional", "integrated"]), everything)

    # With two treatment times every kind is prepared
    assert len(plot_data(treated_regions=ADOPTERS, treatment_times=[2005, 2005, 2006, 2006]).specs.plot_types) == 5
