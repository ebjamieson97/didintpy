"""Input handling and degenerate data: covariates without within-cell variation or collinear within a cell, treatment
times outside the sample, period detection, repeated treated regions, gvar columns, column types, date formats."""

import math
import re
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from helpers import *

from didintpy import DiDIntError
from didintpy.data_checks import process_covariates
from didintpy.date_helpers import get_max_period

FROM_GVAR = dict(gvar="gvar", treated_regions=None, treatment_times=None)
DATED = PANEL.assign(date=pd.to_datetime(PANEL["year"].astype(str) + "-01-01"))


def run_dated(data=DATED, *, time="date", treated_regions=TREATED, treatment_times=TIMES, **kwargs):
    """didint() with a date column as the time column; whole years become 1 January."""
    if treatment_times is not None:
        treatment_times = [date(t, 1, 1) if isinstance(t, int) else t for t in treatment_times]
    return quietly(didint, "y", "region", time, data, treated_regions=treated_regions, treatment_times=treatment_times,
                   nperm=9, seed=1234, **kwargs)


def test_a_covariate_that_is_constant_within_every_cell_changes_nothing():
    # A covariate measured at the region-period level is absorbed by the cell dummies. Its values here are ones
    # whose within-cell demeaning is not exact in floating point, which would leave rounding noise for the slope
    # regressions to fit.
    number = PANEL.groupby(["region", "year"], sort=False).ngroup() + 1
    panel = PANEL.assign(unemp=[round(3 + 6 * abs(math.sin(12.9898 * i)), 1) for i in number],
                         income=[round(30000 + 30000 * abs(math.sin(78.233 * i)), 2) for i in number])
    for ccc in ("hom", "region", "time", "add", "int"):
        without = table(panel, ccc=ccc, agg="rgt")
        for covariates in (["unemp"], ["unemp", "income"]):
            assert close(table(panel, ccc=ccc, agg="rgt", covariates=covariates)["att_rgt"], without["att_rgt"])
        base = table(panel, ccc=ccc, agg="rgt", covariates=COVARIATES)
        both = table(panel, ccc=ccc, agg="rgt", covariates=[*COVARIATES, "unemp", "income"])
        assert close(both["att_rgt"], base["att_rgt"]) and close(both["agg_att"], base["agg_att"])

    # The estimates do not depend on edgecase either (two treated regions with different treatment times and one
    # control, so that every ATT(r,t) has a single control)
    trio = of_region(panel, "s01", "s03", "s06")
    for ccc in ("hom", "region", "time"):
        edge, no_edge = (table(trio, treated_regions=["s01", "s03"], treatment_times=[2004, 2006], ccc=ccc, agg="rgt",
                               covariates=["x1", "unemp"], edgecase=edgecase) for edgecase in (True, False))
        assert close(edge["att_rgt"], no_edge["att_rgt"])
        assert np.isfinite(numbers(edge["se_att_rgt"])).all() and all_missing(no_edge["se_att_rgt"])

    # Region-period level data (one observation per cell): no covariate has within-cell variation, so every ccc
    # gives the estimates without covariates
    aggregated = PANEL.groupby(["region", "year"], as_index=False)[["y", "x1", "x2"]].mean()
    without = table(aggregated)
    for ccc in ("hom", "region", "time", "add", "int"):
        assert close(table(aggregated, ccc=ccc, covariates=COVARIATES)["att_cohort"], without["att_cohort"])


def test_int_with_covariates_collinear_with_the_intercept_within_a_cell():
    # A factor covariate whose reference category does not occur in one cell: that cell's dummies add up to one.
    # One of them must be dropped there, so that adding a constant to every outcome changes no estimate.
    in_cell = ((PANEL["region"] == "s06") & (PANEL["year"] == 2005)).to_numpy()
    n_cell = in_cell.sum()
    categories = np.array(["u", "v", "w"])[np.arange(1, len(PANEL) + 1) % 3]
    categories[in_cell] = np.array(["v", "w"])[np.arange(1, n_cell + 1) % 2]
    panel = PANEL.assign(cat=categories)

    def kept_in_cell(*columns):
        # The covariates kept in a cell: the pruning rule applied to the cell's centered covariates
        W = np.column_stack(columns).astype(float)
        return np.flatnonzero(first.prune_covariate_columns(W - W.mean(axis=0)).kept[0]).tolist()

    # Collinearity is recognized through the rounding error that centering leaves behind, with a tolerance wide
    # enough not to depend on the processor. The covariate listed last is the one dropped. Covariates that are
    # not collinear are all kept.
    assert kept_in_cell(categories[in_cell] == "v", categories[in_cell] == "w") == [0]
    order = np.arange(n_cell) % 3
    assert kept_in_cell(order == 0, order == 1, order == 2) == [0, 1]
    x1 = PANEL["x1"].to_numpy()[in_cell]
    assert kept_in_cell(x1, 1000 + 3 * x1) == [0] and kept_in_cell(x1, 1e6 + x1 / 7) == [0]
    assert kept_in_cell(x1, PANEL["x2"].to_numpy()[in_cell]) == [0, 1] and kept_in_cell(x1, x1**2) == [0, 1]

    def atts(data):
        return table(data, ccc="int", agg="rgt", covariates=["cat"], ref={"cat": "u"})["att_rgt"]

    assert close(atts(panel.assign(y=panel["y"] + 100)), atts(panel), atol=1e-8)

    # Numeric covariates with x2 an exact linear function of x1 plus a constant in one cell
    numeric = PANEL.assign(x2=np.where(in_cell, 2 + 3 * PANEL["x1"], PANEL["x2"]))
    shifted = numeric.assign(y=numeric["y"] + 100)
    assert close(table(shifted, agg="rgt", covariates=COVARIATES)["att_rgt"], table(numeric, agg="rgt", covariates=COVARIATES)["att_rgt"],
                 atol=1e-8)

    # A cell with as many observations as coefficients before the collinear dummy is dropped
    assert np.isfinite(numbers(atts(panel[~in_cell | (np.cumsum(in_cell) <= 3)]))).all()


@pytest.mark.parametrize("weighting", ["both", "none"])
def test_hc4_with_weighted_regressions_and_few_controls(weighting):
    # The single treated row of an ATT(r,t) regression has leverage 1, which rounding can put just above 1. Its
    # HC4 standard error is NaN, as for HC2 and HC3, and nothing fails.
    for n_controls in range(2, 8):
        data = of_region(PANEL, *TREATED, *CONTROLS[:n_controls])
        rgt = table(data, hc="hc4", weighting=weighting, agg="rgt")
        assert np.isnan(numbers(rgt["se_att_rgt"])).all() and not all_missing(rgt["se_att_rgt"])
        assert np.isfinite(rgt["se_agg_att"][0]) and np.isfinite(table(data, hc="hc4", weighting=weighting)["se_agg_att"][0])


def test_treatment_times_outside_the_sample():
    # A region treated at or before the first period is treated throughout: it is neither a treated region of the
    # analysis nor a valid control, and its observations are dropped
    times = [2004, 2004, 2006, 2006, 2001]
    always_treated = table(treatment_times=times, agg="rgt")
    first_four = dict(treated_regions=TREATED[:4], treatment_times=TIMES[:4], agg="rgt")
    assert same_table(always_treated, table(PANEL[PANEL["region"] != "s05"], **first_four))
    assert not close(always_treated["att_rgt"], table(**first_four)["att_rgt"], atol=1e-6)
    messages = warnings_of(didint, "y", "region", "year", PANEL, treated_regions=TREATED, treatment_times=times, nperm=9)
    assert any("treated at or before the first date" in message for message in messages)
    # The same through start_date
    windowed = table(start_date=2005, agg="rgt")
    assert set(windowed["region"]) == {"s03", "s04", "s05"}
    late = PANEL[~PANEL["region"].isin(["s01", "s02"]) & (PANEL["year"] >= 2005)]
    assert same_table(windowed, table(late, treated_regions=TREATED[2:], treatment_times=TIMES[2:], agg="rgt"))

    # A region treated after the last date is untreated throughout and serves as a control
    after = [*TIMES[:4], date(2008, 6, 1)]
    later = run_dated(treatment_times=after, agg="rgt").table
    assert same_table(later, run_dated(**first_four).table) and "s05" not in set(later["region"])
    messages = warnings_of(didint, "y", "region", "date", DATED, treated_regions=TREATED,
                           treatment_times=[date(2004, 1, 1)] * 2 + [date(2006, 1, 1)] * 2 + after[-1:], nperm=9)
    assert any("treated after the last date" in message for message in messages)

    # No treated region within the sample
    with pytest.raises(DiDIntError, match="None of the treated regions"):
        run(treated_regions=["s01"], treatment_times=[2001])


def test_treatment_times_inside_the_last_period():
    # Monthly data in yearly periods: observations from a treatment time inside the last year on are in a period
    # of their own, for every region, as if they were from the next year
    monthly = pd.DataFrame([(r, date(year, month, 1), math.sin(37.0 * i + 5 * year + month) / 10, math.cos(11.0 * i * month + year))
                            for i, r in enumerate("abcdef") for year in range(2001, 2005) for month in range(1, 13)],
                           columns=["region", "date", "y", "x"])
    late = monthly["date"] >= date(2004, 10, 1)
    monthly.loc[late & (monthly["region"] == "a"), "y"] += 1
    yearly = monthly.assign(date=[2005 if d >= date(2004, 10, 1) else d.year for d in monthly["date"]])
    for ccc in ("hom", "int"):
        for kwargs in (dict(agg="rgt"), dict(agg="cohort", notyet=True)):
            in_months, in_years = (
                quietly(didint, "y", "region", "date", data, treated_regions=["a", "b"], treatment_times=times, covariates=["x"],
                        ccc=ccc, freq=freq, nperm=9, seed=1, **kwargs).table
                for data, times, freq in ((monthly, [date(2004, 10, 1), date(2003, 1, 1)], "year"), (yearly, [2005, 2003], None)))
            # (apart from the last date of the data)
            assert same_table(in_months.drop(columns="end_date"), in_years.drop(columns="end_date"))
            assert (in_months["end_date"][0], in_years["end_date"][0]) == ("2004", "2005")
    effect = quietly(didint, "y", "region", "date", monthly, treated_regions="a", treatment_times=date(2004, 10, 1), freq="year", nperm=5)
    assert 0.8 < effect.agg["att"][0] < 1.2

    # Two dates that the automatic period length puts in one period
    two = pd.DataFrame({"region": list("aaaabbbbcccc"), "date": [date(2020, 1, 1), date(2020, 1, 11)] * 6,
                        "y": [1.0, 5, 2, 6, 0, 1, 1, 2, 3, 3, 4, 4]})
    result = quietly(didint, "y", "region", "date", two, treated_regions="a", treatment_times=date(2020, 1, 11), nperm=5)
    assert close(result.agg["att"], [3.5])


def test_categories_do_not_depend_on_the_order_of_the_rows():
    # Four categories, not all of them in every cell, so that under "int" cells drop some
    i = np.arange(1, len(PANEL) + 1)
    panel = PANEL.assign(cat=np.array(["w", "a", "m", "e"])[(i * i + i // 7) % 4])
    for ccc in ("hom", "int"):
        for ref in (None, {"cat": "m"}):
            original, *others = (table(data, ccc=ccc, agg="rgt", covariates=["cat", "x1"], ref=ref)["att_rgt"]
                                 for data in (panel, panel[::-1], *(pd.concat([panel[panel["cat"] == c], panel[panel["cat"] != c]])
                                                                    for c in "wame")))
            assert all(close(other, original, atol=1e-9) for other in others)
    assert process_covariates(["cat"], panel, None)[1] == ["cat_e", "cat_m", "cat_w"]
    assert process_covariates(["cat"], panel, {"cat": "m"})[1] == ["cat_a", "cat_e", "cat_w"]


def test_automatic_period_length():
    def period_of(*dates):
        return str(get_max_period([date(d, 1, 1) if isinstance(d, int) else date(*d) for d in dates]))

    assert period_of(*range(2001, 2009)) == "1 year"
    assert period_of(2001, 2003, 2005, 2007) == "2 years"
    assert period_of(1995, 2000, 2005, 2010) == "5 years"       # gaps of 1826, 1827 and 1826 days
    assert period_of(1990, 2000, 2010, 2020) == "10 years"
    assert period_of(2001, 2007, 2013) == "6 years"
    assert period_of(1999, 2006, 2013) == "7 years"
    assert period_of(1896, 1900, 1904) == "4 years"             # 1900 is not a leap year
    assert period_of((2001, 1, 1), (2002, 2, 5)) == "2 years"   # 400 days: rounded up
    assert period_of((2001, 1, 1), (2001, 2, 1), (2001, 3, 1)) == "1 month"
    assert period_of((2001, 1, 1), (2001, 1, 8)) == "1 week"

    # Five-yearly data gives the estimates of the yearly data it was relabelled from
    def relabel(year):
        return 2001 + 5 * (year - 2001)

    five_yearly = run(PANEL.assign(year=relabel(PANEL["year"])), treatment_times=[relabel(year) for year in TIMES], agg="rgt")
    assert five_yearly.specs.period == "5 years"
    assert close(five_yearly.sub["att"], table(agg="rgt")["att_rgt"])


def test_a_treated_region_can_only_be_listed_once():
    for time in (2004, 2005):
        with pytest.raises(DiDIntError, match="listed more than once"):
            run(treated_regions=[*TREATED, "s01"], treatment_times=[*TIMES, time])
    with pytest.raises(DiDIntError, match="same length"):
        run(treatment_times=[2004, 2006])

    # A gvar column that is not constant within a region
    panel = PANEL.copy()
    panel.loc[panel.index[panel["region"] == "s01"][0], "gvar"] = 2005
    with pytest.raises(DiDIntError, match="more than one value in the 'gvar' column"):
        run(panel, **FROM_GVAR)


def test_gvar_columns():
    reference = table(agg="rgt")
    # 0, missing or empty for never-treated regions, in a number, nullable or date column
    year = PANEL["region"].map(COHORTS)
    for column in (year, year.fillna(0).astype(int), year.astype("Int64"), year.astype("Float64")):
        assert same_table(table(PANEL.assign(gvar=column), agg="rgt", **FROM_GVAR), reference)
    starts = PANEL["region"].map({r: pd.Timestamp(g, 1, 1) for r, g in COHORTS.items()})
    dates = pd.Series([None if pd.isna(start) else start.date() for start in starts], dtype=object)
    for column in (starts, dates):
        assert close(run_dated(DATED.assign(gvar=column), agg="rgt", **FROM_GVAR).table["att_rgt"], reference["att_rgt"])

    # Blank text marks a never-treated region too
    text = PANEL.assign(year=PANEL["year"].astype(str))
    by_text = [table(text.assign(gvar=[str(COHORTS.get(r, never)) for r in PANEL["region"]]), date_format="yyyy", agg="rgt", **FROM_GVAR)
               for never in ("0", "", "  ")]
    assert same_table(by_text[1], by_text[0]) and same_table(by_text[2], by_text[0])

    # Rows with a missing region are dropped, with gvar as with treated_regions
    kept = np.arange(len(PANEL)) % 17 != 0
    with_gvar = table(PANEL.assign(region=PANEL["region"].astype(object).where(kept, None)), agg="rgt", **FROM_GVAR)
    assert close(with_gvar["att_rgt"], table(PANEL[kept], agg="rgt")["att_rgt"])


def test_numbers_given_as_floats():
    reference = table()
    assert same_table(table(hc=1.0), reference) and same_table(table(hc=1), reference)
    assert same_table(table(freq="year", freq_multiplier=1.0), reference)
    assert same_table(table(start_date=2001.0, end_date=np.float64(2008)), reference)
    assert same_table(table(treatment_times=np.array(TIMES, dtype=float)), reference)
    with pytest.raises(DiDIntError, match="freq_multiplier"):
        run(freq="year", freq_multiplier=0)
    with pytest.raises(DiDIntError, match="'hc' must be one of"):
        run(hc=7)


def test_dates_and_date_formats():
    reference = table()
    # Date formats are not case sensitive, and an unrecognized one is an error
    lower = run_dated(freq="year", date_format="yyyy-mm-dd")
    assert (lower.specs.start_date, lower.specs.end_date) == ("2001-01-01", "2008-01-01")
    assert same_table(run_dated(freq="year", date_format="YYYY-MM-DD").table, lower.table)
    with pytest.raises(DiDIntError, match="date_format"):
        run_dated(date_format="garbage")

    # String dates in the data and in treatment_times
    text = run_dated(PANEL.assign(text=PANEL["year"].astype(str) + "/06/15"), time="text",
                     treatment_times=[f"{year}/01/01" for year in TIMES], date_format="yyyy/mm/dd", freq="year")
    assert close(text.table["att_cohort"], reference["att_cohort"])

    # Every kind of date is accepted, in the data and as a treatment time
    dates = [t.date() for t in DATED["date"]]
    for column in (DATED["date"], DATED["date"].astype("datetime64[s]"), pd.Series(dates, dtype=object)):
        data = PANEL.assign(date=column)
        for convert in (pd.Timestamp, np.datetime64, datetime.fromisoformat, date.fromisoformat):
            result = run_dated(data, treatment_times=[convert(f"{year}-01-01") for year in TIMES])
            assert close(result.table["att_cohort"], reference["att_cohort"])


def test_column_types():
    # The types that pandas uses for the same data give the same results
    reference = table(PANEL, covariates=["x1", "x2"], ccc="hom")
    dtypes = [{"region": object}, {"region": "string"}, {"region": "category"},
              {"y": "Float64", "x1": "Float64", "x2": "Int64", "year": "Int64"}, {"x2": bool}, {"year": float}]
    for dtype in dtypes:
        assert same_table(table(PANEL.astype(dtype), covariates=["x1", "x2"], ccc="hom"), reference), dtype

    # String, category and object factor covariates
    labels = pd.Series(np.array(["b", "a", "c"])[np.arange(len(PANEL)) % 3])
    reference = table(PANEL.assign(f=labels.astype(object)), covariates=["f"], ccc="hom")
    for dtype in ("string", "category"):
        assert same_table(table(PANEL.assign(f=labels.astype(dtype)), covariates=["f"], ccc="hom"), reference)

    # Regions that are numbers
    numbered = PANEL.assign(region=PANEL["region"].str[1:].astype(int))
    by_number = table(numbered, treated_regions=[1, 2, 3, 4, 5], agg="region")
    assert by_number["region"].tolist() == ["1", "2", "3", "4", "5"] and close(by_number["att_r"], table(agg="region")["att_r"])
    # An index other than 0, 1, 2, ... does not matter
    assert same_table(table(PANEL.set_index(np.zeros(len(PANEL), dtype=int))), table())


def test_the_data_must_be_a_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        didint("y", "region", "year", PANEL.to_dict("list"), treated_regions=TREATED, treatment_times=TIMES)


def test_didint_plot_accepts_the_argument_shapes_that_didint_accepts():
    pair = dict(treated_regions=["s01", "s02"])
    for plot_type in ("all", "event"):
        lists = plot_data(**pair, treatment_times=[2004, 2004], plot_type=plot_type)
        # A single treatment time for several treated regions, and a single treated region
        assert same_plot(plot_data(**pair, treatment_times=2004, plot_type=plot_type), lists)
        assert same_plot(plot_data(treated_regions="s01", treatment_times=2004, plot_type=plot_type),
                         plot_data(treated_regions=["s01"], treatment_times=[2004], plot_type=plot_type))
        # A single covariate, and a tuple of covariates
        assert same_plot(plot_data(**pair, treatment_times=2004, plot_type=plot_type, covariates="x1"),
                         plot_data(**pair, treatment_times=2004, plot_type=plot_type, covariates=["x1"]))
        assert same_plot(plot_data(**pair, treatment_times=2004, plot_type=plot_type, covariates=("x1", "x2")), lists)
        with pytest.raises(DiDIntError, match="same length"):
            plot_data(treated_regions=["s01", "s02", "s03"], treatment_times=[2004, 2006], plot_type=plot_type)
        with pytest.raises(DiDIntError, match="listed more than once"):
            plot_data(treated_regions=["s01", "s01"], treatment_times=[2004, 2004], plot_type=plot_type)
    with pytest.raises(DiDIntError, match="not a valid 'ccc' option"):
        plot_data(treated_regions=["s01"], treatment_times=2004, ccc="homm")


def test_randomization_inference_needs_every_regions_long_difference():
    # s1 is the only region treated in 2003 and is not observed in 2006. That period only matters for the 2005
    # cohort, where s1 could not stand in as a treated region: no randomization inference.
    cohorts = {"s1": 2003, "s3": 2005}
    data = small_panel(cohorts, effect=1.0, noise=0.3)
    gap = data[~((data["region"] == "s1") & (data["year"] == 2006))]
    assert run_small(data, cohorts)["ri_pval_agg_att"][0] > 0
    with_gap = run_small(gap, cohorts)
    assert all_missing(with_gap["ri_pval_att_cohort"]) and all_missing(with_gap["ri_pval_agg_att"]) and all_missing(with_gap["nperm"])

    # The kernel p-value falls back to the ordinary one when the placebo estimates do not vary, also when their
    # standard deviation is only zero up to rounding
    assert est.ri_pvalue_kernel(np.full(3, 0.2), 0.5) == (1 + 0) / (3 + 1)
    assert est.ri_pvalue_kernel(np.full(10, 0.1 + 0.2), 0.3) == 1.0
    # A p-value needs a finite estimate
    assert est.ri_pvalue(np.array([0.1, -0.2]), np.nan) is pd.NA
    assert est.ri_pvalue_kernel(np.array([0.1, -0.2, 0.3]), np.nan) is pd.NA


def test_the_jackknife_with_a_single_region_cohort_or_policy():
    # Deleting the only treated region of a cohort leaves that cohort's ATT undefined, so it has no jackknife SE,
    # and the aggregate is defined over the other cohorts: its jackknife SE is reported. Neither gives a warning.
    cohorts = {"s1": 2003, "s2": 2003, "s3": 2005}
    data = small_panel(cohorts, effect=1.0, noise=0.3)
    arguments = dict(treated_regions=list(cohorts), treatment_times=list(cohorts.values()), nperm=399, seed=1234)
    for kwargs in [dict(agg=agg) for agg in ("cohort", "simple", "time", "calendar")] + [
            dict(agg="policy", treated_policies=["A", "A", "B"], combine_policies=True)]:
        messages = warnings_of(didint, "y", "region", "year", data, **arguments, **kwargs)
        assert not any("jackknife" in message.lower() for message in messages)
    result = run_small(data, cohorts)
    assert result["jknifese_att_cohort"][0] > 0 and result["jknifese_att_cohort"][1] is pd.NA
    assert result["jknifese_agg_att"][0] > 0 and result["jknifepval_agg_att"][0] > 0
    pooled = run_small(data, cohorts, agg="policy", treated_policies=["A", "A", "B"], combine_policies=True)
    assert pooled["jknifese_att_p"][0] > 0 and pooled["jknifese_att_p"][1] is pd.NA and pooled["jknifese_att_pool"][0] > 0


def random_panel(years, repeat=3, seed=1):
    rows = [(r, t) for r in "ABCD" for t in years for _ in range(repeat)]
    return pd.DataFrame(rows, columns=["region", "year"]).assign(y=np.random.default_rng(seed).normal(size=len(rows)))


def test_dates_outside_the_range_used_and_regions_treated_late_or_not_in_the_data():
    yearly = random_panel([1990, *range(2000, 2007)])
    recent = yearly[yearly["year"] >= 2000]
    reference = run(recent, treated_regions=["A", "B"], treatment_times=[2002, 2004])

    # A date before start_date does not change the automatic period length
    assert same_table(run(yearly, treated_regions=["A", "B"], treatment_times=[2002, 2004], start_date=2000).table, reference.table)
    plotted = plot_data(yearly, treated_regions=["A", "B"], treatment_times=[2002, 2004], start_date=2000, covariates=None)
    assert plotted.specs.period_labels == [str(year) for year in range(2000, 2007)]

    # Regions treated after the last date are controls, whatever notyet and end_date
    for notyet in (False, True):
        only_a_b = run(recent, treated_regions=["A", "B"], treatment_times=[2002, 2004], notyet=notyet).agg["att"][0]
        all_listed = run(recent, treated_regions=list("ABCD"), treatment_times=[2002, 2004, 2010, 2011], notyet=notyet)
        assert all_listed.agg["att"][0] == only_a_b
        wide = run(recent, treated_regions=list("ABC"), treatment_times=[2002, 2004, 2008], notyet=notyet, end_date=2010)
        assert wide.agg["att"][0] == only_a_b
    with pytest.raises(DiDIntError, match="No control regions were found"):
        run(recent, treated_regions=list("ABCD"), treatment_times=[2002, 2004, 2005, 2006])
    # and one treated before the first date is dropped, also with an earlier start_date
    early = run(recent, treated_regions=["A", "B"], treatment_times=[1997, 2003], start_date=1995)
    without_a = run(recent[recent["region"] != "A"], treated_regions="B", treatment_times=2003)
    assert early.agg["att"][0] == pytest.approx(without_a.agg["att"][0])

    # A listed region that is not in the data does not move the observations of the others
    monthly = random_panel([date(year, month, 1) for year in range(2000, 2006) for month in range(1, 13)], repeat=1)
    monthly["policy"] = np.where(monthly["region"] == "A", "p", "q")
    times = [date(2002, 1, 1), date(2004, 1, 1), date(2003, 7, 1)]
    for kwargs in ({}, dict(agg="policy", pvar="policy")):
        expected = run(monthly, treated_regions=["A", "B"], treatment_times=times[:2], freq="year", **kwargs)
        absent = run(monthly, treated_regions=["A", "B", "ZZ"], treatment_times=times, freq="year", **kwargs)
        assert absent.agg["att"].tolist() == expected.agg["att"].tolist()

    # The dates of the results are those of the data, not of the extra period or the grid
    late = dict(treated_regions=["A", "B"], treatment_times=[date(2002, 1, 1), date(2005, 7, 1)], freq="year")
    for date_format, dates in ((None, ("2000", "2005")), ("yyyy-mm-dd", ("2000-01-01", "2005-12-01"))):
        for specs in (run(monthly, date_format=date_format, **late).specs,
                      plot_data(monthly, date_format=date_format, covariates=None, **late).specs):
            assert (specs.start_date, specs.end_date) == dates


def test_a_range_of_dates_with_a_single_period_or_date():
    for command in (run, plot_data):
        options = dict(treated_regions="A", treatment_times=2003, start_date=2002, freq="year", covariates=None)
        with pytest.raises(DiDIntError, match="only one period between 2002 and 2003"):
            command(random_panel(range(2001, 2005)), end_date=2003, freq_multiplier=5, **options)
        with pytest.raises(DiDIntError, match="at least two different dates"):
            command(random_panel(range(2001, 2005)), end_date=2002, **options)


def test_treated_regions_that_enter_no_estimate():
    # s05 (treated in 2007) is not observed in 2006, the period before its treatment
    panel = PANEL[~((PANEL["region"] == "s05") & (PANEL["year"] == 2006))]
    without = PANEL[PANEL["region"] != "s05"]
    for ccc in ("hom", "int"):
        # left out of everything, the first stage and the randomization inference included
        assert same_table(table(panel, ccc=ccc, covariates="x1"),
                          table(without, treated_regions=TREATED[:4], treatment_times=TIMES[:4], ccc=ccc, covariates="x1"))
        # a control for the earlier cohorts: it stays, and randomization inference is not possible
        notyet = table(panel, ccc=ccc, covariates="x1", notyet=True)
        assert notyet["agg_att"][0] is not pd.NA and notyet["ri_pval_agg_att"][0] is pd.NA
    # Without never-treated regions the last cohort has no ATT(r,t) for lack of controls: it is
    # still a control for the others, and randomization inference is possible
    assert table(PANEL[PANEL["region"].isin(TREATED)], notyet=True)["ri_pval_agg_att"][0] is not pd.NA
    messages = warnings_of(didint, "y", "region", "year", panel, treated_regions=TREATED, treatment_times=TIMES, nperm=5)
    assert any("left out of the analysis: s05" in message for message in messages)
    assert same_plot(plot_data(panel), plot_data(without, treated_regions=TREATED[:4], treatment_times=TIMES[:4]))


def test_infinite_values_count_as_missing():
    panel = PANEL.astype({"year": float})
    for column in ("y", "x1", "year"):
        for dtype in (float, "Float64", object):
            changed, expected = panel.astype({column: dtype}), panel.astype({column: dtype})
            changed.loc[2, column], expected.loc[2, column] = -np.inf, None
            assert same_table(table(changed, covariates="x1"), table(expected, covariates="x1"))
            assert changed.loc[2, column] == -np.inf     # the user's data are not changed
    messages = warnings_of(didint, "y", "region", "year", panel.assign(y=panel["y"].where(panel.index != 2, np.inf)),
                           treated_regions=TREATED, treatment_times=TIMES, nperm=5)
    assert any("infinite values in the 'outcome' column" in message for message in messages)

    # Never-treated regions coded as infinite in gvar
    coded = panel.assign(g=panel["region"].map(COHORTS).fillna(np.inf))
    assert same_table(table(coded, treated_regions=None, treatment_times=None, gvar="g"), table(panel))
    with pytest.raises(DiDIntError, match="No treated regions were found"):
        run(coded.assign(g=0.0), treated_regions=None, treatment_times=None, gvar="g")
    with pytest.raises(DiDIntError, match="cannot contain missing or infinite"):
        run(treatment_times=[np.inf, *TIMES[1:]])


def test_fractional_years_are_an_error():
    with pytest.raises(DiDIntError, match="fractional years in the 'time' column"):
        run(PANEL.assign(year=PANEL["year"] + 0.25 * (PANEL.index % 4)))
    with pytest.raises(DiDIntError, match="fractional years in the treatment times"):
        run(treatment_times=[t + 0.5 for t in TIMES])
    with pytest.raises(DiDIntError, match="fractional years in 'start_date'"):
        run(start_date=2001.5)
    with pytest.raises(DiDIntError, match="cannot be missing or infinite"):
        run(end_date=np.nan)


def test_factor_order_of_categories_blank_text_and_single_categories():
    i = np.arange(1, len(PANEL) + 1)
    code = (i * i + i // 7) % 4
    # The same categories in the same order: 1, 2, 3, 10 and a, b, c, d
    panel = PANEL.assign(code=np.array([2, 10, 1, 3])[code], letter=np.array(["b", "d", "a", "c"])[code], flag=code == 1)
    panel["flag_text"] = panel["flag"].map({True: "true", False: "false"})

    def names_of(covariates, ref=None, factor=None):
        return process_covariates(covariates, panel, ref, factor)[1]
    assert names_of(["code"], factor=["code"]) == ["code_2", "code_3", "code_10"]
    assert names_of(["code"], {"code": 3}, ["code"]) == ["code_1", "code_2", "code_10"]
    assert names_of(["flag"], factor=["flag"]) == ["flag_not_0"]
    assert names_of(["code"]) == ["code"]
    for ccc in ("hom", "int", "add"):
        options = {"ccc": ccc, "agg": "rgt"}
        expected = table(panel, covariates=["letter", "x1"], **options)
        for dtype in (int, float, "Int64", "category"):
            coded = panel.astype({"code": dtype})
            assert same_table(table(coded, covariates=["code", "x1"], factor="code", **options), expected)
        assert same_table(table(panel, covariates=["code", "x1"], factor=["code"], ref={"code": "3"}, **options),
                          table(panel, covariates=["letter", "x1"], ref={"letter": "c"}, **options))
        assert same_table(table(panel, covariates="flag", factor="flag", **options), table(panel, covariates="flag_text", **options))
    plots = [quietly(didint_plot, "y", "region", "year", panel, treated_regions=TREATED, treatment_times=TIMES, **options).integrated2
             for options in ({"covariates": "code", "factor": "code"}, {"covariates": "letter"})]
    pd.testing.assert_frame_equal(*plots)
    call = dict(treated_regions=TREATED, treatment_times=TIMES, covariates="code", nperm=5)
    messages = warnings_of(didint, "y", "region", "year", panel, factor="cod", **call)
    assert "'factor' contains 'cod', which is not one of the 'covariates'. It is ignored." in messages
    assert same_table(table(panel, covariates="code", factor="cod"), table(panel, covariates="code"))
    with pytest.raises(DiDIntError, match="Reference category '7' not found"):
        run(panel, covariates="code", factor="code", ref={"code": 7})

    # A categorical column decides the order of its categories
    panel["levels"] = pd.Categorical(panel["letter"], categories=["c", "a", "d", "b", "unused"])
    assert names_of(["levels"]) == ["levels_a", "levels_d", "levels_b"]
    panel["renamed"] = panel["letter"].map({"c": "p", "a": "q", "d": "r", "b": "s"})
    assert same_table(table(panel, covariates="levels"), table(panel, covariates="renamed"))

    # Blank text is missing; the user's data are not changed
    without, blank = panel.astype({"letter": object}), panel.astype({"letter": object})
    without.loc[[3, 8], "letter"] = None
    blank.loc[[3, 8], "letter"] = ["", "  "]
    expected = table(without, covariates="letter")
    for dtype in (object, "string", "category"):
        data = blank.astype({"letter": dtype})
        assert same_table(table(data, covariates="letter"), expected)
        assert data.loc[3, "letter"] == ""
    call = {"treated_regions": TREATED, "treatment_times": TIMES, "nperm": 5}
    messages = warnings_of(didint, "y", "region", "year", blank, covariates="letter", **call)
    assert any("blank text in the 'letter' column" in message for message in messages)

    # A covariate with a single category is left out
    panel = panel.assign(one="a", number_one=1)
    messages = warnings_of(didint, "y", "region", "year", panel, covariates=["one", "x1", "number_one"], factor="number_one", **call)
    assert any("only one category and are left out: one, number_one" in message for message in messages)
    result = run(panel, covariates=["one", "x1"])
    assert result.specs.covariates == ["x1"]
    assert same_table(table(panel, covariates=["one", "x1"]), table(panel, covariates="x1"))
    assert run(panel, covariates="one", ref={"one": "a"}).specs.covariates == []
    assert same_table(table(panel, covariates="one"), table(panel))


def test_reference_categories_and_the_names_of_dummies():
    panel = PANEL.assign(cat=np.array(["a", "b", "c"])[np.arange(1, len(PANEL) + 1) ** 2 // 2 % 3])
    with pytest.raises(DiDIntError, match="not one of the 'covariates'"):
        run(panel, covariates=["cat"], ref={"Cat": "b"})
    with pytest.raises(DiDIntError, match="not a categorical covariate"):
        run(panel, covariates=["cat", "x1"], ref={"x1": "b"})

    # A dummy with the name of another covariate
    panel = panel.assign(cat_b=panel["x2"])
    for covariates in (["cat_b", "cat"], ["cat", "cat_b"]):
        renamed = [cov.replace("cat_b", "x2") for cov in covariates]
        assert close(run(panel, covariates=covariates).agg["att"], run(panel, covariates=renamed).agg["att"])
    assert process_covariates(["cat", "cat_b"], panel, None)[1] == ["cat_b_", "cat_c", "cat_b"]

    # Categories of different types, and a covariate with many categories
    mixed = panel["cat"].map({"a": 1, "b": "b", "c": 2.5}).astype(object).astype("category")
    assert close(run(panel.assign(cat=mixed), covariates="cat").agg["att"], run(panel, covariates="cat").agg["att"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        run(panel.assign(cat=[f"c{i % 130}" for i in range(len(panel))]), covariates="cat")


def test_unusable_data_and_treated_regions():
    with pytest.raises(DiDIntError, match="The data have no rows"):
        run(PANEL[:0])
    with pytest.raises(DiDIntError, match="No observations are left"):
        run(PANEL.assign(y=np.nan))
    with pytest.raises(DiDIntError, match="No treated regions were found"):
        run(treated_regions=[], treatment_times=[])

    # Regions stored as 1.0, 2.0, ... and given as integers
    numbered = PANEL.assign(region=PANEL["region"].str[1:].astype(float))
    for kwargs in ({}, dict(agg="policy", treated_policies="p")):
        tables = [table(numbered, treated_regions=[kind(r[1:]) for r in TREATED], **kwargs) for kind in (int, float)]
        assert same_table(*tables)

    # A categorical region column with integer categories and a missing value
    regions = PANEL["region"].str[1:].astype(int).astype("category")
    regions[0] = None
    assert close(run(PANEL.assign(region=regions), treated_regions=[1, 2, 3, 4, 5]).agg["att"], run(PANEL[1:]).agg["att"])


def test_edge_case_standard_errors_where_a_covariate_fits_a_cell_exactly():
    x = [0, 1, 0, 1, 1, 0]
    y = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0]     # y = 1 - x in (B, 2000)
    data = pd.DataFrame({"region": np.repeat(["A", "B"], 12), "year": np.tile(np.repeat([2000, 2001], 6), 2), "x": x * 4,
                         "y": np.array(y, dtype=float)})

    def se(ccc):
        return run(data, treated_regions="A", treatment_times=2001, covariates="x", ccc=ccc, edgecase=True).agg["se"][0]

    assert se("int") is pd.NA
    data.loc[(data["region"] == "B") & (data["year"] == 2001), "x"] = 0
    before = (data["region"] == "B") & (data["year"] == 2000)
    for constant in (1.0, 0.3, 1 / 3):
        data.loc[before, "y"] = constant
        assert se("region") is pd.NA
    # A small but genuine variance still counts
    data.loc[before, "y"] = 1 + 1e-6 * np.array([1, 2, 0, 4, 1, 3])
    assert se("region") > 0


def test_covariates_with_the_names_of_internal_columns_and_repeated_names():
    names = ["outcome", "demeaned_outcome", "date", "lambda", "n"]
    panel = PANEL.assign(**{name: PANEL["x1"] for name in names})
    renamed = PANEL[["region", "year", "y", "x1"]].rename(columns={"y": "response", "x1": "y"})
    for ccc in ("hom", "time", "region", "add", "int"):
        expected = table(panel, covariates="x1", ccc=ccc)
        for name in names:
            assert same_table(table(panel, covariates=name, ccc=ccc), expected)
        assert same_table(quietly(didint, "response", "region", "year", renamed, treated_regions=TREATED, treatment_times=TIMES,
                                  covariates="y", ccc=ccc, nperm=9, seed=1234).table, expected)
        twice = run(panel, covariates=["x1", "x1"], ccc=ccc)
        assert same_table(twice.table, expected) and list(twice.specs.covariates) == ["x1"]


def test_a_ccc_option_given_twice_is_used_once():
    assert same_plot(plot_data(ccc=["hom", "HOM", "int", "hom"]), plot_data(ccc=["hom", "int"]))
    assert same_plot(plot_data(ccc=["all", "all"]), plot_data(ccc="all"))


def test_months_with_one_or_two_digits():
    panel = PANEL.assign(when=[f"{2001 + (m - 1) // 12}m{(m - 1) % 12 + 1}" for m in PANEL["year"] - 2001 + 8])
    times = [f"2001m{t - 2001 + 8}" if t < 2006 else f"2002m{t - 2005}" for t in TIMES]
    result = quietly(didint, "y", "region", "when", panel, treated_regions=TREATED, treatment_times=times, date_format="yyyym00",
                     nperm=9, seed=1234)
    assert panel["when"].str.len().nunique() == 2
    assert close(result.agg["att"], run().agg["att"])
    panel.loc[0, "when"] = "2001"
    with pytest.raises(DiDIntError, match="must look like 2001m9 or 2001m12, but found 2001 in the 'time' column"):
        didint("y", "region", "when", panel, treated_regions=TREATED, treatment_times=times, date_format="yyyym00")


def test_month_end_dates_give_periods_that_end_with_the_month():
    for first, step in [("2001-06", 3), ("2001-02", 1), ("2001-04", 1), ("2001-02", 12), ("2000-11", 6)]:
        months = {year: pd.Period(first, "M") + step * (year - 2001) for year in range(2001, 2009)}
        starts = {year: month.start_time.date() for year, month in months.items()}
        ends = {year: month.end_time.date() for year, month in months.items()}
        for options in ({}, {"freq": "month", "freq_multiplier": step}):
            results = [quietly(didint, "y", "region", "when", PANEL.assign(when=PANEL["year"].map(dates)), treated_regions=TREATED,
                               treatment_times=[dates[t] for t in TIMES], covariates="x1", agg="rgt", nperm=9, seed=1, **options)
                       for dates in (starts, ends)]
            assert same_table(results[0].agg, results[1].agg) and close(results[0].sub["att"], results[1].sub["att"])
        plotted = quietly(didint_plot, "y", "region", "when", PANEL.assign(when=PANEL["year"].map(ends)), treated_regions=TREATED,
                          treatment_times=[ends[t] for t in TIMES], freq="month", freq_multiplier=step, plot_type="conditional")
        assert sorted(plotted.conditional["time"].unique()) == [f"{day:%Y/%m/%d}" for day in ends.values()]


def test_two_treatment_times_within_one_period():
    dates = pd.date_range("2001-01-01", "2008-12-01", freq="MS")
    monthly = pd.DataFrame([(r, day) for r in "abcd" for day in dates for _ in range(2)], columns=["region", "date"])
    monthly["y"] = np.sin(np.arange(len(monthly)))

    def warned(times, freq="year", function=didint, **kwargs):
        messages = warnings_of(function, "y", "region", "date", monthly, treated_regions=["a", "b"], treatment_times=times,
                               freq=freq, **kwargs)
        return [m for m in messages if m.startswith("THE ESTIMATES MAY BE BIASED")]

    for times in ([date(2004, 3, 1), date(2004, 10, 1)], [date(2008, 3, 1), date(2008, 10, 1)]):
        message, = warned(times, nperm=5)
        assert "count as treated: b. Use a shorter period length" in message
    assert len(warned([date(2004, 3, 1), date(2004, 10, 1)], function=didint_plot)) == 1
    assert not warned([date(2004, 3, 1), date(2004, 10, 1)], freq="month", nperm=5)
    assert not warned([date(2004, 3, 1), date(2004, 3, 1)], nperm=5)
    assert not warned([date(2004, 3, 1), date(2005, 10, 1)], nperm=5)


def test_treated_regions_not_observed_before_or_from_their_treatment_time():
    without = PANEL[PANEL["region"] != "s01"]
    others = TREATED[1:]
    for observed in (PANEL["year"] >= 2004, PANEL["year"] < 2004):
        partial = PANEL[(PANEL["region"] != "s01") | observed]
        for times, message in ((TIMES, "No ATT can be computed"), (2004, "not observed both before and from their treatment time")):
            messages = warnings_of(didint, "y", "region", "year", partial, treated_regions=TREATED, treatment_times=times, nperm=5)
            assert any(message in m and m.endswith("left out of the analysis: s01") for m in messages)
            rest = times[1:] if isinstance(times, list) else times
            assert same_table(table(partial, treatment_times=times, covariates="x1"),
                              table(without, treated_regions=others, treatment_times=rest, covariates="x1"))
        with pytest.raises(DiDIntError, match="None of the treated regions is observed both before and from its treatment time"):
            run(partial, treated_regions="s01", treatment_times=2004)
        assert same_plot(plot_data(partial, treatment_times=2004), plot_data(without, treated_regions=others, treatment_times=2004))


def test_spaces_around_region_names():
    spaces = PANEL.assign(region=[r + " " if i % 2 else " " + r for i, r in enumerate(PANEL["region"])], g=PANEL["region"].map(COHORTS))
    before = spaces["region"].copy()
    for data in (spaces, spaces.astype({"region": "category"})):
        for regions in ({}, dict(gvar="g", treated_regions=None, treatment_times=None)):
            assert same_table(table(data, covariates="x1", **regions), table(covariates="x1"))
        assert same_plot(plot_data(data), plot_data(PANEL))
    assert spaces["region"].equals(before)      # the user's data are not changed
    assert same_table(table(treated_regions=[r + " " for r in TREATED]), table())


def test_blank_dates_freq_multiplier_without_freq_and_the_hint_about_start_date():
    # Blank text in the time column is missing
    text = PANEL.assign(year=PANEL["year"].astype(str).astype(object))
    blank, missing = text.copy(), text.copy()
    blank.loc[blank.index[:3], "year"] = ["", "  ", ""]
    missing.loc[missing.index[:3], "year"] = None
    options = dict(treatment_times=[str(t) for t in TIMES], date_format="yyyy")
    messages = warnings_of(didint, "y", "region", "year", blank, treated_regions=TREATED, nperm=5, **options)
    assert "Found blank text in the 'time' column. Treating it as missing." in messages
    assert same_table(table(blank, **options), table(missing, **options))

    # freq_multiplier has no effect without freq
    messages = warnings_of(didint, "y", "region", "year", PANEL, treated_regions=TREATED, treatment_times=TIMES, nperm=5, freq_multiplier=2)
    assert "'freq_multiplier' is only used together with 'freq'. It is ignored." in messages
    assert same_table(table(freq_multiplier=2), table())

    # Dates on 1 July with periods from 1 January on: the period before a treatment in May is empty
    july = PANEL.assign(year=[date(y, 7, 1) for y in PANEL["year"]])
    may = [date(2004, 5, 1), date(2006, 5, 1)]
    hint = "because of 'start_date': the periods start on 2001-01-01, but the first date in the data used is 2001-07-01"
    with pytest.raises(DiDIntError, match=re.escape(hint)):
        run(july, treated_regions=["s01", "s03"], treatment_times=may, start_date=2001)
    messages = warnings_of(didint, "y", "region", "year", july, treated_regions=["s01", "s03"], treatment_times=[may[0], date(2006, 1, 1)],
                           start_date=2001, nperm=5)
    assert any("s01" in m and hint in m for m in messages)
    aligned = [table(july, treated_regions=["s01", "s03"], treatment_times=may, start_date=start) for start in (None, date(2000, 7, 1))]
    assert same_table(*aligned)
    # also when the treatment is on the date of the data
    messages = warnings_of(didint, "y", "region", "year", july, treated_regions=["s01", "s03"], nperm=5, start_date=2001,
                           treatment_times=[date(2004, 7, 1), date(2005, 7, 1)])
    assert any(hint in m for m in messages)


@pytest.mark.parametrize("date_format, write, start, first_date", [
    ("mm/dd/yyyy", "%m/%d/%Y", "01/01/2001", "07/01/2001"), ("yyyy/mm/dd", "%Y/%m/%d", "2001/01/01", "2001/07/01")])
def test_messages_write_dates_as_the_user_does(date_format, write, start, first_date):
    july = PANEL.assign(year=[date(y, 7, 1).strftime(write) for y in PANEL["year"]])
    with pytest.raises(DiDIntError, match=f"the periods start on {start}, but the first date in the data used is {first_date}"):
        run(july, treated_regions=["s01", "s03"], treatment_times=[date(y, 5, 1).strftime(write) for y in (2004, 2006)],
            date_format=date_format, start_date=start)
    messages = warnings_of(didint, "y", "region", "year", PANEL, treated_regions=["s01", "s03", "s04"],
                           treatment_times=[2004, 2006, 2010], nperm=5)
    assert any("last date of the data used (2008)" in m for m in messages)


def test_a_blank_region_name_is_missing():
    rows = PANEL.index[PANEL["region"] == "s01"][:7]
    blank, missing = PANEL.astype({"region": object}), PANEL.astype({"region": object})
    blank.loc[rows, "region"] = ["", " ", "", "", "", "", ""]
    missing.loc[rows, "region"] = None
    messages = warnings_of(didint, "y", "region", "year", blank, treated_regions=TREATED, treatment_times=TIMES, nperm=5)
    assert "Found blank text in the 'region' column. Treating it as missing." in messages
    assert same_table(table(blank), table(missing))
    blank["g"] = blank["region"].map(COHORTS).fillna(0)
    blank.loc[rows, "g"] = 2004
    assert same_table(table(blank, gvar="g", treated_regions=None, treatment_times=None), table(missing))
