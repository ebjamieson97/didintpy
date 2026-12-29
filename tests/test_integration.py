"""The integrated estimator: ATT(r,t)'s against stored values of an independent implementation and against direct
computations of the DID-INT paper's eqs. 46 to 48, and the edge-case standard errors under ccc = "int"."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import *


@pytest.mark.parametrize("notyet", [False, True])
@pytest.mark.parametrize("ccc", ["hom", "region", "time", "int"])
def test_estimates_match_an_independent_implementation(ccc, notyet):
    # weighting = "both"; the reference numbers are in data/integrated_reference.csv
    reference = pd.read_csv(DATA / "integrated_reference.csv")
    reference = reference[(reference["ccc"] == ccc) & (reference["notyet"] == notyet)]

    def level(name):
        return reference[reference["level"] == name]

    def estimate(agg):
        return table(covariates=COVARIATES, ccc=ccc, agg=agg, notyet=notyet)

    rgt = estimate("rgt")
    ours = {(row.region, row.t.year): row.att_rgt for row in rgt.itertuples()}
    assert len(ours) == len(level("att_rt"))
    assert all(ours[row.region, int(row.t)] == pytest.approx(row.estimate, abs=1e-8) for row in level("att_rt").itertuples())
    ours = {(row.gvar.year, row.time.year): row.att_gt for row in estimate("simple").itertuples()}
    assert all(ours[int(row.g), int(row.t)] == pytest.approx(row.estimate, abs=1e-8) for row in level("att_gt").itertuples())
    cohort = estimate("cohort")
    ours = {row.treatment_time.year: row.att_cohort for row in cohort.itertuples()}
    assert all(ours[int(row.g)] == pytest.approx(row.estimate, abs=1e-8) for row in level("att_g").itertuples())
    assert cohort["agg_att"][0] == pytest.approx(level("att")["estimate"].iloc[0], abs=1e-8)
    ours = {row.region: row.att_r for row in estimate("region").itertuples()}
    assert all(ours[row.region] == pytest.approx(row.estimate, abs=1e-8) for row in level("att_r").itertuples())


@pytest.mark.parametrize("notyet", [False, True])
@pytest.mark.parametrize("ccc", ["hom", "region", "time", "add", "int"])
def test_integration_changes_att_rt_only_under_int(ccc, notyet):
    lambda_df, _, fit = first_stage_of(PANEL, ccc, COVARIATES)
    diff_df, ri_diff_df = long_differences(PANEL, lambda_df, fit.cells, use_pre_controls=notyet)
    plain = est.build_att_rt(diff_df, "both", "hc1")
    integrated = est.build_att_rt(diff_df, "both", "hc1", integration=fit)

    # Size of the covariate terms that integration adds to the treated regions' long differences
    rows = diff_df[diff_df["treat"] == 1]
    terms = [est.slope_change_term(fit, row.index_t, row.index_g1, row.index_t) for row in rows.itertuples()]
    if ccc in ("hom", "region"):
        # Slopes do not change over time: the term is zero in every long difference
        assert np.abs(terms).max() < 1e-10
    else:
        assert np.abs(terms).max() > 1e-3
    if ccc == "int":
        assert np.abs(numbers(integrated["att"]) - numbers(plain["att"])).max() > 1e-3
    else:
        # For "time" and "add" the terms are nonzero but cancel between treated and controls
        assert close(integrated["att"], plain["att"]) and close(integrated["se"], plain["se"])

    # The batched engine used by the jackknife and the randomization inference reproduces the integrated ATT(r,t)'s
    long_diffs = pd.concat([diff_df, ri_diff_df], ignore_index=True)
    regions = long_diffs["region"].unique().tolist()
    data = engine.build_engine(long_diffs, est.att_rt_cells(integrated), regions, "both", integration=fit)
    L, P = engine.assignment_row(regions, {r: date(g, 1, 1) for r, g in COHORTS.items()}, dict.fromkeys(TREATED, "1"), {"1": 1})
    results = est.sub_aggregate_results(integrated, "rgt", "both", "hc1")
    assert close(engine.engine_estimates(data, results, "rgt", "both", notyet, L[None, :], P[None, :]).sub[0], results["att_rgt"])


def test_without_covariates_every_ccc_gives_the_cell_mean_estimator():
    reference = table(ccc="int", agg="rgt")["att_rgt"]
    for ccc in ("add", "time", "hom", "region"):
        assert close(table(ccc=ccc, agg="rgt")["att_rgt"], reference)


def dummy_regression(ccc):
    """One regression of y on cell dummies and the covariates interacted with period dummies ("time") or with region
    dummies and period dummies ("add"). Returns functions of (region, year) for lambda and gamma."""
    regions, years = sorted(PANEL["region"].unique()), sorted(PANEL["year"].unique())
    cells = [(r, year) for r in regions for year in years]
    X = PANEL[COVARIATES].to_numpy(dtype=float)
    columns = [(PANEL["region"] == r) & (PANEL["year"] == year) for r, year in cells]
    blocks = [PANEL["year"] == year for year in years]
    if ccc == "add":
        blocks = [PANEL["region"] == r for r in regions] + blocks
    design = np.column_stack(columns + [X[:, j] * block for block in blocks for j in range(2)]).astype(float)
    beta = np.linalg.pinv(design, rcond=1e-10) @ PANEL["y"].to_numpy()
    slopes = beta[len(cells):].reshape(len(blocks), 2)

    def gamma(r, year):
        time_part = slopes[len(blocks) - len(years) + years.index(year)]
        return time_part if ccc == "time" else time_part + slopes[regions.index(r)]

    return lambda r, year: beta[cells.index((r, year))], gamma


@pytest.mark.parametrize("ccc", ["time", "add", "int"])
def test_integrated_long_differences_match_eqs_46_and_47(ccc):
    lambda_df, _, fit = first_stage_of(PANEL, ccc, COVARIATES)
    if ccc == "int":
        def lambda_of(r, year):
            return CellRegression(PANEL, r, year).beta[0]

        def gamma(r, year):
            return CellRegression(PANEL, r, year).beta[1:]
    else:
        lambda_of, gamma = dummy_regression(ccc)

    # Long differences of the treated region itself (eq. 46) and of controls evaluated at the treated
    # region's covariate means (eq. 47)
    for target, source, t, g1 in [("s01", "s01", 2006, 2003), ("s01", "s07", 2006, 2003), ("s03", "s11", 2008, 2005),
                                  ("s05", "s05", 2007, 2006), ("s05", "s09", 2008, 2006)]:
        direct = lambda_of(source, t) - lambda_of(source, g1) + (gamma(source, t) - gamma(source, g1)) @ cell_xbar(PANEL, target, t)
        k_t, k_g1 = (fit.cells.row(source, date(year, 1, 1)) for year in (t, g1))
        ours = lambda_df["lambda"][k_t] - lambda_df["lambda"][k_g1]
        ours += est.slope_change_term(fit, k_t, k_g1, fit.cells.row(target, date(t, 1, 1)))
        assert ours == pytest.approx(direct, abs=1e-8)


def test_att_rt_under_int_is_that_of_eq_48():
    # The treated region's integrated long difference minus the n-weighted mean of the never-treated regions'
    rgt = table(covariates=COVARIATES, ccc="int", agg="rgt")
    for row in rgt[rgt["region"].isin(["s01", "s05"])].itertuples():
        t, g1 = row.t.year, row.gvar.year - 1
        xbar = cell_xbar(PANEL, row.region, t)
        change = {r: CellRegression(PANEL, r, t).at(xbar) - CellRegression(PANEL, r, g1).at(xbar) for r in [row.region, *CONTROLS]}
        weights = [len(cell_rows(PANEL, c, t)) + len(cell_rows(PANEL, c, g1)) for c in CONTROLS]
        expected = change[row.region] - np.average([change[c] for c in CONTROLS], weights=weights)
        assert row.att_rgt == pytest.approx(expected, abs=1e-8)


# Region s01 (treated 2004) with a single control (s06). Region s03, treated in 2006, makes the adoption
# staggered, so that s01 has an ATT(r,t) in every period from 2004 on.
TRIO = of_region(PANEL, "s01", "s03", "s06")


def run_trio(**kwargs):
    return table(TRIO, treated_regions=["s01", "s03"], treatment_times=[2004, 2006], agg="rgt", **kwargs)


@pytest.mark.parametrize("hc", ["hc0", "hc1"])
def test_edge_case_se_under_int_is_conditional_on_the_covariates(hc):
    edge = run_trio(ccc="int", covariates=COVARIATES, edgecase=True, hc=hc)
    no_edge = run_trio(ccc="int", covariates=COVARIATES, edgecase=False, hc=hc)
    assert all_missing(no_edge["se_att_rgt"])
    assert close(edge["att_rgt"], no_edge["att_rgt"])
    for row in edge[edge["region"] == "s01"].itertuples():
        t = row.t.year
        cells = [CellRegression(TRIO, r, year, hc) for r in ("s01", "s06") for year in (t, 2003)]
        a = np.concatenate([[1.0], cell_xbar(TRIO, "s01", t)])

        # The ATT is the combination of the four cells' fitted values at the treated cell's covariate means
        fitted = [a @ cell.beta for cell in cells]
        assert row.att_rgt == pytest.approx(fitted[0] - fitted[1] - fitted[2] + fitted[3], abs=1e-8)
        # Var(ATT(r,t) | X) is the sum of the variances of the four fitted values
        assert row.se_att_rgt == pytest.approx(np.sqrt(sum(a @ cell.V @ a for cell in cells)), rel=1e-8)
        # An edge-case SE has no p-value
        assert row.pval_att_rgt is pd.NA


@pytest.mark.parametrize("hc", ["hc0", "hc1"])
def test_edge_case_se_without_covariates_is_the_sum_of_four_variances_of_means(hc):
    def variance_of_mean(r, year):
        y = cell_rows(TRIO, r, year)["y"]
        return y.var(ddof=1 if hc == "hc1" else 0) / len(y)

    edge = run_trio(ccc="int", edgecase=True, hc=hc)
    for row in edge[edge["region"] == "s01"].itertuples():
        variance = sum(variance_of_mean(r, year) for r in ("s01", "s06") for year in (row.t.year, 2003))
        assert row.se_att_rgt == pytest.approx(np.sqrt(variance), rel=1e-8)
    # Under HC0 it is the same for every ccc, as none has covariates to adjust for. (Under HC1 the
    # degrees-of-freedom factor is that of the regression that estimates the cells together.)
    if hc == "hc0":
        for ccc in ("hom", "region", "time"):
            assert close(run_trio(ccc=ccc, edgecase=True, hc=hc)["se_att_rgt"], edge["se_att_rgt"], rtol=1e-8)


def test_edge_case_se_integrated_with_intercept_variances_only():
    # With covariance matrices that only have an intercept entry, the result is the square root of the sum
    fit = first.CovariateFit(["x1"], None, None, np.full((4, 1), 5.0), None)
    for cell, variance in enumerate([0.4, 0.3, 0.2, 0.1]):
        fit.cell_vcov[cell] = np.array([[variance, 0.0], [0.0, 0.0]])
    assert est.edge_case_se_integrated(fit, (0, 1), (2, 3)) == pytest.approx(1.0)
    # A missing cell gives a missing SE
    del fit.cell_vcov[3]
    assert est.edge_case_se_integrated(fit, (0, 1), (2, 3)) is pd.NA


def test_edge_case_se_under_int_tracks_the_sampling_sd_given_the_covariates():
    # A short Monte Carlo. Two regions (T treated in 2002, C control), two periods, and cell-specific slopes
    # that do not cancel. The covariates are drawn once and held fixed; only the errors are redrawn, so the
    # sampling SD is the one conditional on the covariates. This is common adoption with two regions and two
    # periods, where the ATT is that of the four cells and has the same edge-case standard error.
    generator = np.random.default_rng(20260115)
    cells = [("T", 2001, 0.0, 0.5, 0.0), ("T", 2002, 1.0, 1.5, 0.8), ("C", 2001, 0.3, 1.0, 0.2), ("C", 2002, 0.6, 0.2, 0.5)]
    parts = []
    for r, year, intercept, slope, x_mean in cells:
        x1, x2 = x_mean + generator.standard_normal(60), generator.standard_normal(60)
        parts.append(pd.DataFrame({"region": r, "year": year, "x1": x1, "x2": x2, "signal": intercept + slope * x1 + 0.3 * x2}))
    design = pd.concat(parts, ignore_index=True)

    def draw_panel():
        return design.assign(y=design["signal"] + generator.standard_normal(len(design)))

    def direct_att(panel):
        x = cell_xbar(panel, "T", 2002)
        at = {(r, year): CellRegression(panel, r, year).at(x) for r in "TC" for year in (2001, 2002)}
        return at["T", 2002] - at["T", 2001] - at["C", 2002] + at["C", 2001]

    sampling_sd = np.std([direct_att(draw_panel()) for _ in range(400)], ddof=1)
    standard_errors = []
    for _ in range(15):
        panel = draw_panel()
        agg = run(panel, treated_regions="T", treatment_times=2002, covariates=COVARIATES, ccc="int", edgecase=True).agg
        assert agg["att"][0] == pytest.approx(direct_att(panel), abs=1e-8)
        standard_errors.append(agg["se"][0])
    assert 0.85 < np.mean(standard_errors) / sampling_sd < 1.15
