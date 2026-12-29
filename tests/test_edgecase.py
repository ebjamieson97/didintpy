"""edgecase = True: an ATT(r,t) whose regression has exactly two rows (the treated region and a single control) gets its
standard error from the covariances of the lambdas instead of leaving it missing. Estimates do not depend on it."""

import numpy as np
import pytest
from helpers import *

# Two treated regions in different cohorts and one control, so every ATT(r,t) regression has two rows
TRIO = of_region(PANEL, "s01", "s03", "s06")


@pytest.mark.parametrize("ccc", ["int", "region", "time", "hom"])
def test_staggered_adoption_with_a_single_control(ccc):
    # Sub-aggregates with a single ATT(r,t) report its SE; those with several get their SE from the spread of
    # their ATT(r,t)'s either way
    for agg in AGGS:
        edge, no_edge = (table(TRIO, treated_regions=["s01", "s03"], treatment_times=[2004, 2006], covariates=COVARIATES, ccc=ccc,
                               agg=agg, edgecase=edgecase) for edgecase in (True, False))
        se, no_edge_se = numbers(edge["se_" + suffix_of(agg)]), numbers(no_edge["se_" + suffix_of(agg)])
        assert np.isfinite(se).all()
        if agg in ("rgt", "simple", "time", "calendar"):
            assert np.isnan(no_edge_se).any()
        # The ATTs are the same, and where both report an SE, they agree
        assert close(edge[suffix_of(agg)], no_edge[suffix_of(agg)]) and close(edge["agg_att"], no_edge["agg_att"])
        both = ~np.isnan(no_edge_se)
        assert close(se[both], no_edge_se[both])


@pytest.mark.parametrize("ccc", ["int", "region", "time", "hom"])
def test_common_adoption_with_one_control_and_many_periods(ccc):
    # The regression on region and period effects has residuals to build its standard error from, so edgecase
    # changes nothing (the edge case of common adoption, two regions and two periods, is in test_common_adoption.py)
    for treated in (["s01"], ["s01", "s02"]):
        edge, no_edge = (run(of_region(PANEL, *treated, "s06"), treated_regions=treated, treatment_times=2004, covariates=COVARIATES,
                             ccc=ccc, edgecase=edgecase).agg for edgecase in (True, False))
        assert np.isfinite(edge["se"][0])
        assert close(edge["att"], no_edge["att"]) and close(edge["se"], no_edge["se"], rtol=1e-8)


def test_edgecase_is_not_available_under_add():
    kwargs = dict(treated_regions=["s01", "s03"], treatment_times=[2004, 2006], covariates=COVARIATES, ccc="add", nperm=1)
    messages = warnings_of(didint, "y", "region", "year", TRIO, edgecase=True, **kwargs)
    assert any("'edgecase' standard errors are not available" in message for message in messages)


@pytest.mark.parametrize("scale", [1.0, 0.1, 12345.678, 1e6 / 3])
def test_a_cell_with_a_constant_outcome_has_no_standard_error_under_int(scale):
    # Its covariate slopes and residuals are zero, and so is its estimated variance
    data = TRIO.assign(y=TRIO["y"] * scale)
    data.loc[(data["region"] == "s06") & (data["year"] == 2005), "y"] = scale
    result = table(data, treated_regions=["s01", "s03"], treatment_times=[2004, 2006], covariates=["x1"], ccc="int", agg="rgt",
                   edgecase=True)
    # s03 is compared with the control's 2005, its period before treatment, and s01 with it in 2005
    missing = ((result["region"] == "s03") | (result["t"].astype(str).str[:4] == "2005")).to_numpy()
    se = numbers(result["se_att_rgt"])
    assert np.isnan(se[missing]).all() and np.isfinite(se[~missing]).all() and missing.any() and (~missing).any()
