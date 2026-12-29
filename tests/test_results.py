"""DiDIntResult: its tables hold the same numbers as the wide table of results; display, accessors and conversion."""

import pickle

import pandas as pd
import pytest
from helpers import *

from didintpy import DiDIntError, DiDIntResult, coef, coefnames, stderror
from didintpy.results import format_number

ESTIMATE_COLUMNS = {"att": "", "se": "se_", "pval": "pval_", "jknife_se": "jknifese_", "jknife_pval": "jknifepval_",
                    "ri_pval": "ri_pval_"}


def same_column(a, b):
    return same_table(pd.DataFrame({"x": list(a)}, dtype=object), pd.DataFrame({"x": list(b)}, dtype=object))


@pytest.mark.parametrize("weighting", ["both", "none"])
@pytest.mark.parametrize("agg", AGGS)
def test_the_tables_match_the_wide_table(agg, weighting):
    result = run(agg=agg, weighting=weighting, covariates=COVARIATES, nperm=29)
    assert isinstance(result, DiDIntResult)
    wide = result.table
    assert result.agg["estimate"].tolist() == ["Aggregate ATT"]
    for column, prefix in ESTIMATE_COLUMNS.items():
        assert same_column(result.agg[column], wide[prefix + "agg_att"][:1])
        assert same_column(result.sub[column], wide[prefix + suffix_of(agg)])

    # Sub-aggregates: the key columns of the aggregation, then the estimates and the weight
    keys = [column for column, _ in est.SUB_AGG_SPECS[agg].keys]
    assert list(result.sub) == [*keys, *ESTIMATE_COLUMNS, "weight"]
    assert all(result.sub[key].equals(wide[key]) for key in keys)
    assert close(result.sub["weight"], wide["weights"]) and (weighting == "both") != all_missing(result.sub["weight"])

    # The ATT of each treated region and period, and the specification
    assert list(result.att_rt) == ["region", "gvar", "t", "g1", "periods_post_treat", "att", "se", "pval", "n_t", "n", "n_controls"]
    assert set(result.att_rt["region"]) == set(TREATED)
    if agg == "rgt":
        assert close(result.att_rt["att"], result.sub["att"])
    specs = result.specs
    assert (specs.agg, specs.ccc, specs.weighting, specs.covariates) == (agg, "int", weighting, COVARIATES)
    assert (specs.nperm, specs.seed) == (29, 1234)
    assert (specs.period, specs.start_date, specs.end_date, specs.adoption) == ("1 year", "2001", "2008", "staggered")
    assert set(wide["adoption"]) == {"staggered"}


@pytest.mark.parametrize("agg", POLICY_AGGS)
def test_policy_aggregations(agg):
    # Without pooling: one row per policy
    result = run(agg=agg, treated_policies=POLICIES)
    first_rows = result.table.drop_duplicates("policy")
    assert result.agg["estimate"].tolist() == ["Policy A", "Policy B"] and "policy_weight" not in result.agg
    for column, prefix in ESTIMATE_COLUMNS.items():
        assert same_column(result.agg[column], first_rows[prefix + "att_p"])
    assert "policy" in result.att_rt and list(result.sub)[0] == "policy"

    # With pooling: the pooled ATT first, and each policy's weight in it
    pooled = run(agg=agg, treated_policies=POLICIES, combine_policies=True, policy_weighting="treated_obs")
    assert pooled.agg["estimate"].tolist() == ["Pooled ATT", "Policy A", "Policy B"]
    assert pooled.agg["att"][0] == pooled.table["att_pool"][0] and pooled.agg["ri_pval"][0] == pooled.table["ri_pval_att_pool"][0]
    weights = pooled.agg["policy_weight"]
    assert weights[0] is pd.NA and weights[1] + weights[2] == pytest.approx(1)
    assert pooled.agg["att"][0] == pytest.approx(weights[1] * pooled.agg["att"][1] + weights[2] * pooled.agg["att"][2])


def test_coef_stderror_and_coefnames():
    result = run()
    assert same_column(coef(result), result.agg["att"]) and same_column(result.coef(level="sub"), result.sub["att"])
    assert same_column(stderror(result), result.agg["se"])
    assert same_column(result.stderror(level="sub", type="jackknife"), result.sub["jknife_se"])
    assert list(coefnames(result)) == ["Aggregate ATT"]
    assert list(result.coefnames(level="sub")) == ["2004-01-01", "2006-01-01", "2007-01-01"]
    assert list(coefnames(run(agg="time"), level="sub"))[:2] == ["0", "1"]
    assert list(coefnames(run(agg="rgt"), level="sub"))[0] == "s01; 2004-01-01; 2004-01-01"
    with pytest.raises(DiDIntError, match="level"):
        coef(result, level="all")
    with pytest.raises(DiDIntError, match="type"):
        stderror(result, type="bootstrap")


def test_results_can_be_pickled_and_printed_in_any_encoding():
    result, plot = run(covariates=["x1"]), plot_data()
    copy = pickle.loads(pickle.dumps(result))
    assert all(same_table(getattr(copy, name), getattr(result, name)) for name in ("agg", "sub", "att_rt", "table"))
    assert copy.specs == result.specs and copy.specs.ccc == result.specs.ccc and str(copy) == str(result)
    assert same_plot(pickle.loads(pickle.dumps(plot)), plot)
    str(result).encode("ascii"), str(plot).encode("ascii")


def test_numbers_have_six_significant_digits():
    expected = {119092.4: "1.19092e5", -119092.4: "-1.19092e5", 119092.03: "119092.0", 119092: "119092.0", 120500.3: "1.205e5",
                100000.3: "1.0e5", 99999.96: "100000.0", 999999.7: "1.0e6", 12345.04: "12345.0", 0.5: "0.5",
                -0.00012345678: "-0.000123457", 1.23456789e-7: "1.23457e-7", float("inf"): "inf"}
    assert {value: format_number(value) for value in expected} == expected


def test_conversion_to_a_dataframe(tmp_path):
    for weighting in WEIGHTINGS:
        result = run(weighting=weighting)
        copy = result.to_dataframe()
        assert copy is not result.table and same_table(copy, result.table)
        copy.to_csv(tmp_path / "results.csv", index=False)
        assert list(pd.read_csv(tmp_path / "results.csv")) == list(result.table)
        copy.loc[0, "agg_att"] = 100.0
        assert result.table["agg_att"][0] != 100.0


def test_missing_values_are_kept_apart_from_nan():
    # A single treated region per ATT(r,t): under HC3 its standard error is an undefined calculation (NaN), while
    # the jackknife SE of a single region is not available (missing)
    result = run(agg="rgt", hc="hc3")
    assert result.sub["se"].isna().sum() in (0, len(result.sub))      # (depends on the pandas version)
    assert not any(value is pd.NA for value in result.sub["se"]) and all_missing(result.sub["jknife_se"])
    assert str(result).count("NaN") > 0 and str(result).count("missing") > 0


def test_display():
    text = str(run(covariates=["x1"], ccc="hom", notyet=True, nperm=29))
    for expected in ["DID-INT results", "Outcome:          y", 'Homogeneous DID-INT (ccc = "hom")', "Covariates:       x1",
                     '"cohort" (by treatment time)', "never-treated and not-yet-treated regions", "1 year, from 2001 to 2008",
                     "HC1", "29 (seed 1234)", "Aggregate ATT", "Sub-aggregate ATTs by treatment time (3)", "jknife_se", "ri_pval"]:
        assert expected in text
    assert "No covariates" in str(run()) and repr(run()) == str(run())

    # Long tables of sub-aggregates are cut off, with a pointer to the full table
    rgt = run(treatment_times=[2002, 2003, 2002, 2003, 2004], agg="rgt")
    assert len(rgt.sub) > 20 and f"... and {len(rgt.sub) - 20} more; see " in str(rgt)
    assert " more; see " not in str(run(agg="rgt"))

    # Policy aggregations
    pooled = str(run(agg="policy", treated_policies=POLICIES, combine_policies=True))
    assert "Pooled ATT and ATT by policy" in pooled and "Sub-aggregate ATTs" not in pooled
    by_policy = str(run(agg="policy_time", treated_policies=POLICIES))
    assert "ATT by policy" in by_policy and "Sub-aggregate ATTs by policy and periods since treatment" in by_policy
