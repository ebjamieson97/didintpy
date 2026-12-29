"""didint(): every aggregation, ccc and option runs, the user's data and generators are left alone, and RI p-values."""

import random

import numpy as np
import pandas as pd
import pytest
from helpers import *

from didintpy import DiDIntError, DiDIntResult


@pytest.mark.parametrize("ccc", ["hom", "region", "time", "add", "int"])
@pytest.mark.parametrize("agg", AGGS)
def test_staggered_adoption_runs_for_every_agg_and_ccc(agg, ccc):
    for truejack in (False, True):
        result = run(covariates=COVARIATES, agg=agg, ccc=ccc, truejack=truejack, nperm=399)
        assert isinstance(result, DiDIntResult)
        assert np.isfinite(numbers(result.sub["att"])).all() and np.isfinite(numbers(result.agg.iloc[0, 1:])).all()


@pytest.mark.parametrize("agg", ["cohort", "region"])
def test_common_adoption_runs(agg):
    for truejack in (False, True):
        result = run(treatment_times=2004, covariates=COVARIATES, agg=agg, ccc="hom", truejack=truejack, nperm=399)
        assert np.isfinite(numbers(result.agg.iloc[0, 1:])).all()


def test_agg_none_raises_an_informative_error():
    with pytest.raises(DiDIntError, match='agg = "none" has been removed'):
        run(agg="none")


def test_gvar_gives_the_same_results():
    panel = PANEL.assign(gvar=PANEL["region"].map(COHORTS))
    by_column = run(panel, gvar="gvar", treated_regions=None, treatment_times=None, covariates=COVARIATES)
    assert same_table(by_column.table, table(covariates=COVARIATES))


def test_string_times_start_date_end_date_and_freq():
    panel = PANEL.assign(year=PANEL["year"].astype(str))
    result = run(panel, treatment_times=[str(year) for year in TIMES], date_format="yyyy", start_date="2002", end_date="2007",
                 freq="yearly", covariates=COVARIATES)
    assert result.specs.start_date == "2002" and result.specs.end_date == "2007"
    in_range = PANEL[PANEL["year"].between(2002, 2007)]
    assert close(result.sub["att"], run(in_range, covariates=COVARIATES).sub["att"])


def test_missing_data():
    generator = np.random.default_rng(1)
    panel = PANEL.astype({"region": object, "x2": float, "year": float})
    for column in ["region", "year", "y", "x1", "x2"]:
        panel[column] = panel[column].mask(generator.random(len(panel)) < 0.05)
    complete = panel.dropna().astype({"year": int})
    for times in (TIMES, 2004):
        with_missing = run(panel, treatment_times=times, covariates=COVARIATES, truejack=True, ccc="hom")
        assert close(with_missing.agg.iloc[0, 1:], run(complete, treatment_times=times, covariates=COVARIATES, truejack=True,
                                                      ccc="hom").agg.iloc[0, 1:], atol=1e-9)


def test_the_callers_data_and_random_number_generators_are_untouched():
    data = PANEL.copy()
    random.seed(7)
    np.random.seed(7)
    states = random.getstate(), np.random.get_state()[1].tolist()
    quietly(didint, "y", "region", "year", data, treated_regions=TREATED, treatment_times=TIMES, covariates=COVARIATES, agg="rgt")
    plot_data(data)
    pd.testing.assert_frame_equal(data, PANEL)
    assert states == (random.getstate(), np.random.get_state()[1].tolist())


def test_the_seed_determines_the_draws():
    for agg in ("cohort", "rgt"):
        same = [table(agg=agg, nperm=150, seed=5) for _ in range(2)]
        assert same_table(*same)
        assert not same_table(same[0], table(agg=agg, nperm=150, seed=6))
    # without a seed, one is drawn and reported, and it reproduces the results
    result = run(seed=None, nperm=150)
    assert same_table(result.table, table(seed=result.specs.seed, nperm=150))


def test_ri_pvalue_counts_ties_including_rounding_level_ties():
    observed = 0.3
    # 0.3 - 5.55e-17 and 0.1 + 0.2 are rounding-level ties; -0.3 is an exact tie in |T*|
    placebos = np.array([0.3 - 5.551115123125783e-17, 0.1 + 0.2, -0.3, 0.31, -0.5, 0.29, 0.0])
    assert est.ri_pvalue(placebos, observed) == (1 + 5) / (7 + 1)
    assert est.ri_pvalue(placebos, -observed) == (1 + 5) / (7 + 1)
    # Placebo estimates that are not finite are dropped
    assert est.ri_pvalue(np.append(placebos, [np.nan, np.inf]), observed) == (1 + 5) / (7 + 1)
    assert est.ri_pvalue(np.array([np.nan]), observed) is pd.NA
    # An observed estimate that is zero up to rounding: every placebo is at least as large. Small estimates that are not
    # zero are still compared as they are.
    zeros_included = np.array([0.0, 0.0, 0.25, -0.5, 1e-17, 0.75])
    assert all(est.ri_pvalue(zeros_included, t) == 1 for t in (0.0, -8.3e-17, 2.2e-16))
    assert all(est.ri_pvalue(scale * zeros_included, scale * 1e-4) == (1 + 3) / 7 for scale in (1e-9, 1, 1e9))


def test_two_category_string_covariate_equals_its_numeric_dummy():
    # "female" is the reference category (first in sorted order), so the dummy is 1 - x2
    panel = PANEL.assign(sex=np.where(PANEL["x2"] == 1, "female", "male"))
    assert close(table(panel, covariates=["x1", "sex"], agg="rgt")["att_rgt"], table(covariates=COVARIATES, agg="rgt")["att_rgt"])
