"""didint_plot() and DiDIntPlot: the tables of plot data, what each kind of plot shows (the layouts of plots.py, which do
not depend on the plotting package) and that Matplotlib draws them.

Periods are numbered from 0 (2001) to 7 (2008): s01, s02 are treated in period 3, s03, s04 in period 5 and s05 in 6."""

import math

import numpy as np
import pandas as pd
import pytest
from helpers import *

from didintpy import DiDIntError, DiDIntPlot
from didintpy import plots as p
from didintpy.plots import plot_layout

NEVER_TREATED = CONTROLS
PERIOD = {r: year - 2001 for r, year in COHORTS.items()}
KINDS = ["event", "conditional", "conditional2", "integrated", "integrated2"]
REGION_TITLES = [f"{r} (treated {year})" for r, year in COHORTS.items()]
YEARS = [str(year) for year in range(2001, 2009)]


@pytest.fixture(scope="module")
def full():
    return plot_data()


@pytest.fixture(scope="module")
def full_notyet():
    return plot_data(notyet=True)


def controls_of(r, period, notyet):
    # The never-treated regions and, with notyet, the regions of later cohorts that are not yet treated, as in didint()
    return NEVER_TREATED + [j for j in TREATED if notyet and PERIOD[j] > max(period, PERIOD[r])]


def lines(layout, panel, group=None, role=None):
    """The points of one panel of a layout, optionally of one line or of one kind of line."""
    series = layout.series[layout.series["panel"] == panel]
    if group is not None:
        series = series[series["group"] == group]
    return series if role is None else series[series["role"] == role]


def conditional_values(plot, ccc):
    """The lambdas and numbers of observations of one ccc option in the conditional table, by (region, period)."""
    rows = plot.conditional[plot.conditional["ccc"] == ccc]
    keys = list(zip(rows["region"], rows["period"]))
    return dict(zip(keys, numbers(rows["lambda"]))), dict(zip(keys, rows["n"]))


def predicted(region, period, x):
    return CellRegression(PANEL, region, 2001 + period).at(x)


def cell_n(region, period):
    return len(cell_rows(PANEL, region, 2001 + period))


# The object and its tables


def test_a_table_for_each_kind_of_plot(full):
    assert isinstance(full, DiDIntPlot)
    assert p.available_plot_types(full) == KINDS == list(full.specs.plot_types)
    assert list(full.conditional) == ["region", "time", "period", "ccc", "lambda", "n"]
    assert list(full.conditional2) == ["region", "time", "period", "ccc", "delta", "n", "treated_region", "base_period", "treat_period"]
    assert list(full.integrated) == ["region", "time", "period", "delta", "n", "treated_region_covars", "treat_period"]
    assert list(full.integrated2) == ["region", "time", "period", "delta", "n", "treated_region_covars", "base_period", "treat_period"]
    assert list(full.event) == ["ccc", "time_since_treatment", "y", "se", "ci_lower", "ci_upper", "ngroup"]
    assert list(full.event_lambdas) == ["ccc", "region", "time_since_treatment", "lambda", "n"]
    for table_ in (full.conditional, full.conditional2, full.integrated, full.integrated2):
        assert not table_.isna().any().any()
        # dates and period numbers go together
        assert table_["time"].tolist() == [str(2001 + period) for period in table_["period"]]

    specs = full.specs
    assert (specs.outcome, specs.notyet, list(specs.covariates)) == ("y", False, COVARIATES)
    assert list(specs.treated_regions) == TREATED and list(specs.treatment_periods) == list(PERIOD.values())
    assert list(specs.treatment_times) == [str(year) for year in TIMES]
    assert (specs.period, specs.start_date, specs.end_date, list(specs.period_labels)) == ("1 year", "2001", "2008", YEARS)
    assert sorted(specs.ccc) == ["add", "hom", "int", "none", "region", "time"]


def test_plot_type_selects_the_kinds_of_plot_data(full, full_notyet):
    assert full_notyet.specs.notyet
    some = plot_data(plot_type=["integrated2", "Event"])
    assert p.available_plot_types(some) == ["event", "integrated2"] == list(some.specs.plot_types)
    assert all(same_table(getattr(some, name), getattr(full, name)) for name in ("event", "event_lambdas", "integrated2"))
    assert len(some.conditional) == len(some.conditional2) == len(some.integrated) == 0
    for kind in ("conditional", "conditional2", "integrated"):
        one = plot_data(plot_type=kind)
        assert p.available_plot_types(one) == [kind] and same_table(getattr(one, kind), getattr(full, kind))
    # The conditional data do not depend on the other ccc options, and neither do the integrated data
    assert same_table(plot_data(ccc=["hom", "time", "region", "add", "none"]).conditional, full.conditional)
    assert same_table(plot_data(ccc="int").integrated, full.integrated)

    # With "all", the kinds that the ccc options do not allow are left out; asked for by name, they are an error
    assert p.available_plot_types(plot_data(ccc="hom")) == ["event", "conditional", "conditional2"]
    only_int = plot_data(ccc="int")
    assert p.available_plot_types(only_int) == ["event", "integrated", "integrated2"] and set(only_int.event["ccc"]) == {"int"}
    for message, kwargs in [('needs "int" among the \'ccc\' options', dict(ccc="hom", plot_type="integrated2")),
                            ('needs a \'ccc\' option other than "int"', dict(ccc="int", plot_type=["event", "conditional"])),
                            ("not a valid 'plot_type'", dict(plot_type="histogram")), ("not a valid 'ccc' option", dict(ccc="homm")),
                            ("'ci' must be between 0 and 1", dict(ci=1.5))]:
        with pytest.raises(DiDIntError, match=message):
            plot_data(**kwargs)


def without_treated(**kwargs):
    return didint_plot("y", "region", "year", PANEL, treatment_times=TIMES, covariates=COVARIATES, **{"ccc": ["hom", "none"], **kwargs})


def test_without_the_treated_regions():
    # Only the conditional data, with a warning under "all"; an error if another kind is asked for by name
    message, = warnings_of(without_treated)
    assert "Only the conditional parallel trends data are prepared" in message
    assert warnings_of(without_treated, plot_type="conditional") == []
    unknown = without_treated(plot_type="conditional")
    assert p.available_plot_types(unknown) == ["conditional"] and list(unknown.specs.treated_regions) == []
    assert list(unknown.specs.treatment_periods) == [3, 5, 6] and list(unknown.specs.treatment_times) == ["2004", "2006", "2007"]
    assert "not specified (treatment times: 2004, 2006, 2007)" in str(unknown)
    for kwargs in (dict(plot_type=["conditional", "event"]), dict(plot_type="integrated", ccc="int")):
        with pytest.raises(DiDIntError, match="need the treated regions"):
            without_treated(**kwargs)

    # Every region is drawn alike, and all treatment periods are marked
    alike = plot_layout(unknown)
    assert set(alike.series["role"]) == {"region"} and alike.series["group"].nunique() == 12
    assert alike.vlines["x"].tolist() == [3, 5, 6, 3, 5, 6]
    for message, kwargs in [("were not given to didint_plot", dict(treated_regions="s01")),
                            ("needs the treated regions", dict(facet="region", ccc="hom")),
                            ('plot_type = "conditional2" were not prepared', dict(plot_type="conditional2"))]:
        with pytest.raises(DiDIntError, match=message):
            plot_layout(unknown, **kwargs)


def test_gvar_gives_the_same_plot_data(full):
    assert same_plot(plot_data(treated_regions=None, treatment_times=None, gvar="gvar"), full)


def test_the_observations_of_a_region_treated_throughout_are_dropped():
    # As in didint(), with a warning
    early = dict(treated_regions=[*TREATED, "s06"], treatment_times=[*TIMES, 2001])
    assert same_plot(plot_data(**early), plot_data(PANEL[PANEL["region"] != "s06"]))
    messages = warnings_of(didint_plot, "y", "region", "year", PANEL, covariates=COVARIATES, **early)
    assert any("Their observations are dropped: s06" in message for message in messages)


def test_display(full):
    text = str(full)
    assert "DID-INT plot data" in text and "s01 (2004)" in text and "never-treated regions" in text
    assert all(f"  {kind.ljust(12)}   {len(getattr(full, kind))} rows" in text for kind in KINDS)
    assert max(map(len, text.split("\n"))) <= 110
    assert p.wrapped_list(["aa", "bb", "cc"], 2, width=6) == "aa, bb,\n  cc"


@pytest.mark.parametrize("notyet", [False, True])
def test_tables_of_changes(notyet, full, full_notyet):
    x = full_notyet if notyet else full
    # conditional2: the change in lambda since the pre-treatment period of the treated region, for that region and
    # its control regions, in every other period
    for option in ("none", "hom", "time", "region", "add"):
        lambdas, n = conditional_values(x, option)
        rows = x.conditional2[x.conditional2["ccc"] == option]
        for row in rows.itertuples():
            assert row.delta == lambdas[row.region, row.period] - lambdas[row.region, row.base_period]
            assert row.n == n[row.region, row.period] + n[row.region, row.base_period]
        assert list(zip(rows["treated_region"], rows["region"], rows["period"])) == [
            (r, j, period) for r in TREATED for period in range(8) if period != PERIOD[r] - 1 for j in [r, *controls_of(r, period, notyet)]]
    assert (x.conditional2["base_period"] == x.conditional2["treat_period"] - 1).all()
    assert x.conditional2["treat_period"].tolist() == [PERIOD[r] for r in x.conditional2["treated_region"]]

    # integrated: the change in the predicted outcome since the previous period, at the covariate means of the
    # treated region (DID-INT paper, eqs. 36-38); integrated2: the same since the pre-treatment period
    for table_, has_base in ((x.integrated, False), (x.integrated2, True)):
        for row in table_.itertuples():
            base = row.base_period if has_base else row.period - 1
            means = cell_xbar(PANEL, row.treated_region_covars, 2001 + row.period)
            assert row.delta == pytest.approx(predicted(row.region, row.period, means) - predicted(row.region, base, means), abs=1e-8)
            assert row.n == cell_n(row.region, row.period) + cell_n(row.region, base)
            assert row.treat_period == PERIOD[row.treated_region_covars]
        assert list(zip(table_["treated_region_covars"], table_["region"], table_["period"])) == [
            (r, j, period) for r in TREATED for period in range(8) if period != (PERIOD[r] - 1 if has_base else 0)
            for j in [r, *controls_of(r, period, notyet)]]
    assert (x.integrated2["base_period"] == x.integrated2["treat_period"] - 1).all()


def test_the_not_yet_treated_controls(full_notyet):
    # For s01 (treated in period 3): s03 and s04 until period 4, s05 until period 5, and never s02 (the same cohort).
    # For s03 (treated in period 5): s05 in period 5 and before, and never s01, s02 or s04.
    def periods(table_, r, control):
        return table_.loc[(table_["treated_region_covars"] == r) & (table_["region"] == control), "period"].tolist()

    x = full_notyet
    assert [periods(x.integrated, "s01", j) for j in ("s02", "s03", "s05")] == [[], [1, 2, 3, 4], [1, 2, 3, 4, 5]]
    assert [periods(x.integrated2, "s03", j) for j in ("s01", "s02", "s04", "s05")] == [[], [], [], [0, 1, 2, 3, 5]]


def test_periods_without_data():
    # A region that is not observed in a period has no change into or out of that period, and a treated region that is
    # not observed in its pre-treatment period has no changes since that period
    gaps = [("s07", 2004), ("s01", 2003)]
    x = plot_data(PANEL[[cell not in gaps for cell in zip(PANEL["region"], PANEL["year"])]])
    s07 = x.integrated[(x.integrated["treated_region_covars"] == "s02") & (x.integrated["region"] == "s07")]
    assert s07["time"].tolist() == ["2002", "2003", "2006", "2007", "2008"]
    assert "s01" not in set(x.conditional2["treated_region"]) | set(x.integrated2["treated_region_covars"])
    assert "s02" in set(x.conditional2["treated_region"]) & set(x.integrated2["treated_region_covars"])


def test_missing_data():
    generator = np.random.default_rng(2)
    panel = PANEL.astype({"region": object, "x2": float, "year": float})
    for column in ["region", "year", "y", "x1", "x2"]:
        panel[column] = panel[column].mask(generator.random(len(panel)) < 0.05)
    assert all(len(getattr(plot_data(panel), kind)) > 0 for kind in KINDS)


# Event study


def test_event_study_data(full):
    # The first stage is that of the other plot data and of didint(), on all regions: the lambdas of the treated regions
    # are those of the conditional table
    for option in ("none", "hom", "time", "region", "add"):
        lambdas, n = conditional_values(full, option)
        rows = full.event_lambdas[full.event_lambdas["ccc"] == option]
        assert len(rows) == 5 * 8
        cells = [(r, PERIOD[r] + since) for r, since in zip(rows["region"], rows["time_since_treatment"])]
        assert rows["lambda"].tolist() == [lambdas[cell] for cell in cells] and rows["n"].tolist() == [n[cell] for cell in cells]
    # The estimates are the means of the treated regions' lambdas, weighted by their numbers of observations
    estimates = {(row.ccc, row.time_since_treatment): row for row in full.event.itertuples()}
    for key, group in full.event_lambdas.groupby(["ccc", "time_since_treatment"]):
        assert estimates[key].y == pytest.approx(np.average(group["lambda"], weights=group["n"]), abs=1e-12)
        assert estimates[key].ngroup == len(group)
    assert list(estimates) == sorted(estimates)
    wider = plot_data(plot_type="event", ci=0.9)
    assert close(wider.event["y"], full.event["y"]) and not close(wider.event["ci_lower"], full.event["ci_lower"])
    assert plot_layout(wider).plot_type == "event" and plot_layout(wider).legend_extras[0] == ("band", "90% confidence interval")


def test_event_study_layout(full):
    options = ["none", "hom", "time", "region", "add", "int"]
    layout = plot_layout(full, plot_type="event")
    assert (layout.plot_type, layout.title, layout.subtitle, layout.xticks) == ("event", "Event study", "", None)
    assert layout.panels == [p.PLOT_CCC_LABELS[option] for option in options]
    assert layout.vlines["panel"].tolist() == list(range(6)) and (layout.vlines["x"] == 0).all()
    for panel, option in enumerate(options):
        rows, series = full.event[full.event["ccc"] == option], lines(layout, panel)
        assert set(series["role"]) == {"estimate"} and series["x"].tolist() == rows["time_since_treatment"].tolist()
        assert close(series["y"], rows["y"])
        # an interval needs 3 treated regions
        enough = rows["ngroup"].to_numpy() >= 3
        for bound in ("lower", "upper"):
            assert close(series[bound], np.where(enough, numbers(rows["ci_" + bound]), np.nan))
        assert enough.any() and not enough.all()
    assert [kind for kind, _ in layout.legend_extras] == ["band", "no_interval"]
    assert layout.legend_extras[0][1] == "95% confidence interval"
    with_two = lines(plot_layout(full, plot_type="event", groupmin=2), 0)
    assert close(with_two["lower"], full.event.loc[full.event["ccc"] == "none", "ci_lower"])

    # The outcome is labelled as adjusted for covariates unless only ccc = "none" is shown
    assert layout.ylabel == "y (covariate-adjusted)" and plot_layout(full, plot_type="event", ccc="none").ylabel == "y"

    # Selected treated regions: the means are those of these regions. Under "none" and "int" the lambdas of a region do
    # not depend on the other regions, so the result is that of didint_plot() for these regions alone.
    alone = plot_data(treated_regions=["s01", "s03"], treatment_times=[2004, 2006], plot_type="event", ccc=["none", "int"])
    selected = plot_layout(full, plot_type="event", treated_regions=["s03", "s01"], ccc=["int", "none"], groupmin=2)
    assert selected.panels == [p.PLOT_CCC_LABELS["none"], p.PLOT_CCC_LABELS["int"]]
    for panel, option in enumerate(["none", "int"]):
        rows, series = alone.event[alone.event["ccc"] == option], lines(selected, panel)
        assert series["x"].tolist() == rows["time_since_treatment"].tolist() and close(series["y"], rows["y"])
        assert close(series["lower"], rows["ci_lower"]) and close(series["upper"], rows["ci_upper"])

    # weights = False: the treated regions count equally, whatever was chosen in didint_plot()
    unweighted = plot_layout(full, plot_type="event", weights=False, ccc="none").series
    none = full.event_lambdas[full.event_lambdas["ccc"] == "none"]
    assert close(unweighted["y"], none.groupby("time_since_treatment")["lambda"].mean())
    assert close(unweighted["y"], plot_data(plot_type="event", weights=False, ccc="none").event["y"])

    # A single treated region (no intervals) and a window of periods; the legend only explains what is in the window
    one = plot_layout(full, plot_type="event", treated_regions="s05", window=(-2, 1)).series
    assert set(one["x"]) == {-2, -1, 0, 1} and all_missing(one["lower"])
    assert [kind for kind, _ in plot_layout(full, plot_type="event", window=(-1, 1)).legend_extras] == ["band"]
    few = plot_layout(full, plot_type="event", groupmin=5).series
    bare = min(t for t in few["x"].unique() if few.loc[few["x"] == t, "lower"].isna().all())
    assert [kind for kind, _ in plot_layout(full, plot_type="event", groupmin=5, window=(bare, bare)).legend_extras] == ["no_interval"]


def test_what_cannot_be_drawn(full):
    for message, plot, kwargs in [
            ("'plot_type' must be", full, dict(plot_type="trends")),
            ('plot_type = "event" were not prepared', plot_data(plot_type="conditional"), dict(plot_type="event")),
            ('plot_type = "integrated2" were not prepared', plot_data(ccc="hom"), dict(plot_type="integrated2")),
            ('plot_type = "conditional" were not prepared', plot_data(ccc="int"), dict(plot_type="conditional")),
            ("Not among the treated regions", full, dict(plot_type="event", treated_regions="s09")),
            ('No data to plot for ccc = "time"', plot_data(ccc="hom"), dict(plot_type="event", ccc="time")),
            ("'window' must be", full, dict(plot_type="event", window=(3, 1))),
            ("No data within 'window'", full, dict(plot_type="event", window=(50, 60))),
            ("'facet' must be", full, dict(facet="cohort")), ("'controls' must be", full, dict(controls="mean")),
            ("cannot select another option", full, dict(plot_type="integrated2", ccc="hom")),
            ("cannot select another option", full, dict(plot_type="integrated", ccc=["int", "hom"]))]:
        with pytest.raises(DiDIntError, match=message):
            plot_layout(plot, **kwargs)


# Conditional parallel trends


def test_conditional_layout_with_one_panel_per_ccc_option(full):
    options = ["none", "hom", "time", "region", "add"]
    # Under "none" the lambdas are the cell means
    none = full.conditional[full.conditional["ccc"] == "none"]
    assert len(full.conditional) == 5 * 12 * 8 and full.conditional["n"].tolist() == [
        cell_n(r, period) for r, period in zip(full.conditional["region"], full.conditional["period"])]
    assert close(none["lambda"], [cell_rows(PANEL, r, 2001 + period)["y"].mean() for r, period in zip(none["region"], none["period"])])

    # The default plot
    layout = plot_layout(full)
    assert (layout.plot_type, layout.legend_title, layout.subtitle) == ("conditional", "Treated region", "")
    assert layout.title == "Conditional parallel trends: y means (covariate-adjusted) by period"
    assert layout.ylabel == "y (covariate-adjusted)"
    assert layout.panels == [p.PLOT_CCC_LABELS[option] for option in options]
    assert tuple(map(list, layout.xticks)) == (list(range(8)), YEARS)
    unadjusted = plot_layout(full, ccc="none")
    assert unadjusted.title == "Conditional parallel trends: y means by period" and unadjusted.ylabel == "y"

    # A line for every region: the treated regions each in their colour, the others as controls
    for panel, option in enumerate(options):
        lambdas, _ = conditional_values(full, option)
        assert lines(layout, panel)["group"].nunique() == 12
        for r in TREATED + NEVER_TREATED:
            series = lines(layout, panel, group=r)
            treated = r in TREATED
            assert series["x"].tolist() == list(range(8)) and series["y"].tolist() == [lambdas[r, period] for period in range(8)]
            assert set(series["role"]) == {"treated" if treated else "control"}
            assert set(series["label"]) == {r if treated else "Control regions"}
            assert set(series["color"]) == {TREATED.index(r) + 1 if treated else 0}
        assert layout.vlines.loc[layout.vlines["panel"] == panel, "x"].tolist() == [3, 5, 6]

    # Selected treated regions keep their colours; the other treated regions are left out
    selected = plot_layout(full, treated_regions=["s03"], ccc="hom")
    assert selected.panels == [p.PLOT_CCC_LABELS["hom"]] and set(selected.series["group"]) == {"s03", *NEVER_TREATED}
    assert set(lines(selected, 0, group="s03")["color"]) == {3} and selected.vlines["x"].tolist() == [5]
    assert plot_layout(full, ccc="all").panels == layout.panels
    assert tuple(map(list, plot_layout(full, window=(2, 5)).xticks)) == ([2, 3, 4, 5], YEARS[2:6])
    assert plot_layout(full, treated_regions="s05", window=(0, 3)).legend_extras == []


def test_many_treated_regions():
    # Every treated region has its own colour and entry in the legend, however many there are. The regions are numbers
    # written as strings, and one can be selected by its number.
    times = {"34": 2000, "57": 1998, "58": 1993, "59": 1997, "61": 1999, "64": 1996, "71": 1991, "72": 1998, "85": 1997, "88": 2000}
    regions = [*times, "11", "12", "13"]
    data = pd.DataFrame([(r, year, math.sin(int(r) * year + i)) for r in regions for year in range(1989, 2002) for i in range(2)],
                        columns=["region", "year", "y"])
    many = plot_data(data, treated_regions=list(times)[::-1], treatment_times=list(times.values())[::-1], covariates=None, ccc="none",
                     plot_type=["conditional", "conditional2"])
    layout = plot_layout(many)

    def colours(layout):
        treated = layout.series[layout.series["role"] == "treated"]
        return dict(zip(treated["group"], treated["color"]))

    assert colours(layout) == {r: i for i, r in enumerate(times, start=1)}
    assert colours(plot_layout(many, treated_regions=[71, 58])) == {"58": 3, "71": 7}
    # Panels of treated regions run from the earliest treated region to the latest
    assert plot_layout(many, facet="region").panels == [f"{r} (treated {times[r]})" for r in sorted(times, key=lambda r: (times[r], r))]
    assert plot_layout(many, plot_type="conditional2", treated_regions=[34, 71, 64]).panels == [
        "71 (treated 1991)", "64 (treated 1996)", "34 (treated 2000)"]


def test_conditional_layout_with_one_panel_per_treated_region(full, full_notyet):
    # The treated region next to the average control region. The average starts at the controls' weighted mean and then
    # adds the weighted mean of their changes, with weights n_t + n_{t-1}
    lambdas, n = conditional_values(full, "hom")
    layout = plot_layout(full, facet="region", ccc="hom")
    assert layout.panels == REGION_TITLES and layout.subtitle == 'ccc = "hom"'
    assert layout.vlines["panel"].tolist() == list(range(5)) and layout.vlines["x"].tolist() == list(PERIOD.values())

    def mean(value, weight):
        return np.average([value(c) for c in NEVER_TREATED], weights=[weight(c) for c in NEVER_TREATED])

    for panel, r in enumerate(TREATED):
        own, average = lines(layout, panel, role="treated"), lines(layout, panel, role="control_mean")
        assert set(own["group"]) == {r} and own["y"].tolist() == [lambdas[r, period] for period in range(8)]
        assert average["x"].tolist() == list(range(8)) and set(average["label"]) == {"Control regions (mean, weighted by observations)"}
        assert average["y"].iloc[0] == pytest.approx(mean(lambda c: lambdas[c, 0], lambda c: n[c, 0]), abs=1e-12)
        changes = [mean(lambda c, t=t: lambdas[c, t] - lambdas[c, t - 1], lambda c, t=t: n[c, t] + n[c, t - 1]) for t in range(1, 8)]
        assert close(np.diff(average["y"]), changes)

    # With equal weights and the same controls in every period, it is the mean of the controls' lambdas
    equal = plot_layout(full, facet="region", ccc="hom", weights=False, treated_regions="s04")
    average = lines(equal, 0, role="control_mean")
    assert equal.panels == ["s04 (treated 2006)"] and set(average["label"]) == {"Control regions (mean)"}
    assert close(average["y"], [np.mean([lambdas[c, period] for c in NEVER_TREATED]) for period in range(8)])

    # One line per control region instead, with the not-yet-treated regions of later cohorts under notyet
    separate = plot_layout(full, facet="region", ccc="hom", controls="separate")
    assert all(set(lines(separate, panel, role="control")["group"]) == set(NEVER_TREATED) for panel in range(5))
    lambdas, n = conditional_values(full_notyet, "hom")
    separate = plot_layout(full_notyet, facet="region", ccc="hom", controls="separate", treated_regions="s01")
    assert [lines(separate, 0, group=j, role="control")["x"].tolist() for j in ("s02", "s03", "s05", "s07")] == [
        [], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5], list(range(8))]
    average = lines(plot_layout(full_notyet, facet="region", ccc="hom", weights=False, treated_regions="s01"), 0, role="control_mean")
    controls = [controls_of("s01", period, True) for period in range(8)]
    assert average["y"].iloc[0] == pytest.approx(np.mean([lambdas[c, 0] for c in controls[0]]), abs=1e-12)
    assert close(np.diff(average["y"]), [np.mean([lambdas[c, t] - lambdas[c, t - 1] for c in controls[t]]) for t in range(1, 8)])

    # The average only depends on the controls' changes: shifting the lambdas of each region by a constant moves the
    # whole line by a constant, also when the set of controls changes
    shifted = {key: value + 10.0 * int(key[0][1:]) for key, value in lambdas.items()}
    for weights in (True, False):
        (periods, values), (_, moved) = (p.average_of_controls(x, n, controls.__getitem__, range(8), weights) for x in (lambdas, shifted))
        assert list(periods) == list(range(8)) and close(np.diff(moved), np.diff(values))

    # Where no control has a change, the line starts again from the controls' mean; periods without any control have no value
    gaps = {("a", 0): 1.0, ("a", 1): 2.0, ("b", 0): 3.0, ("b", 1): 3.0, ("a", 3): 7.0, ("b", 3): 9.0, ("a", 4): 8.0}
    periods, values = p.average_of_controls(gaps, dict.fromkeys(gaps, 1), lambda period: ["a", "b"], range(5), True)
    assert list(periods) == [0, 1, 3, 4] and close(values, [2.0, 2.5, 8.0, 9.0])


@pytest.mark.parametrize("arguments", [dict(facet="region"), dict(facet="region", controls="separate"), dict(plot_type="conditional2")])
def test_grids_of_treated_regions_by_ccc_options(full, arguments):
    # A row of panels per treated region, a column per option, each panel as the plot of its option alone
    options = p.selected_ccc(list(full.conditional["ccc"].unique()), None)
    assert options == ["none", "hom", "time", "region", "add"]
    grid = plot_layout(full, **arguments)
    assert grid.subtitle == "" and grid.ncols == 5
    assert grid.panels == [f'{region}, ccc = "{option}"' for region in REGION_TITLES for option in options]
    for i, option in enumerate(options):
        alone = plot_layout(full, ccc=option, **arguments)
        assert alone.ncols is None and alone.subtitle == f'ccc = "{option}"'
        for region in range(5):
            in_grid, by_itself = (lines(layout, panel).drop(columns="panel") for layout, panel in ((grid, region * 5 + i), (alone, region)))
            assert same_table(in_grid, by_itself)
    two = plot_layout(full, ccc=["region", "hom"], treated_regions="s05", **arguments)
    assert two.panels == ['s05 (treated 2007), ccc = "hom"', 's05 (treated 2007), ccc = "region"'] and two.ncols == 2
    assert two.vlines["x"].tolist() == [6, 6]


# Changes since the pre-treatment period and since the previous period


@pytest.mark.parametrize("notyet", [False, True])
@pytest.mark.parametrize("weights, weighting", [(True, "both"), (False, "none")])
def test_gaps_are_atts(full, full_notyet, notyet, weights, weighting):
    # The treated region's change minus the average of its controls' changes is ATT(r,t) of didint() in every treated
    # period: with the controls weighted by their numbers of observations under weighting = "both" and equally under "none"
    x = full_notyet if notyet else full
    for plot_type, option in [("conditional2", "hom"), ("conditional2", "add"), ("integrated2", "int"), ("integrated", "int")]:
        layout = plot_layout(x, plot_type=plot_type, weights=weights, **({"ccc": option} if option != "int" else {}))
        assert layout.plot_type == plot_type and layout.panels == REGION_TITLES and layout.vlines["x"].tolist() == list(PERIOD.values())
        first_period = 1 if plot_type == "integrated" else 0
        assert tuple(map(list, layout.xticks)) == (list(range(first_period, 8)), YEARS[first_period:])
        rgt = table(covariates=COVARIATES, ccc=option, agg="rgt", weighting=weighting, notyet=notyet)
        for panel, r in enumerate(TREATED):
            own, average = (lines(layout, panel, role=role).set_index("x")["y"] for role in ("treated", "control_mean"))
            assert own.index.tolist() == average.index.tolist() == list(range(first_period, 8))
            atts = {t.year - 2001: att for t, att in zip(rgt.loc[rgt["region"] == r, "t"], rgt.loc[rgt["region"] == r, "att_rgt"])}
            assert sorted(atts) == list(range(PERIOD[r], 8))
            if plot_type == "integrated":
                # (changes since the previous period: only in the first treated period)
                atts = {PERIOD[r]: atts[PERIOD[r]]}
            else:
                assert own[PERIOD[r] - 1] == 0 and average[PERIOD[r] - 1] == 0
            assert all(own[period] - average[period] == pytest.approx(att, abs=1e-8) for period, att in atts.items())


def test_titles_and_labels_of_the_plots_of_changes(full):
    conditional2 = plot_layout(full, plot_type="conditional2", ccc="region")
    assert conditional2.title == "Conditional parallel trends: changes since the pre-treatment period"
    assert conditional2.subtitle == 'ccc = "region"' and conditional2.ylabel == "Change in y (covariate-adjusted)"
    assert plot_layout(full, plot_type="conditional2", ccc="none").ylabel == "Change in y"
    for plot_type, base in [("integrated", "previous"), ("integrated2", "pre-treatment")]:
        layout = plot_layout(full, plot_type=plot_type)
        assert layout.title == f"Integrated parallel trends: changes since the {base} period"
        assert layout.subtitle == "" and layout.ylabel == "Change in predicted y"
        for ccc in ("int", "all", "ALL"):
            assert same_table(plot_layout(full, plot_type=plot_type, ccc=ccc).series, layout.series)
    # a title of one's own replaces both lines
    custom = plot_layout(full, plot_type="conditional2", ccc="region", title="My title")
    assert (custom.title, custom.subtitle) == ("My title", "") and plot_layout(full, plot_type="integrated2", title="").title == ""


def test_one_line_per_control_region(full):
    for plot_type, key, arguments in [("conditional2", "treated_region", {"ccc": "hom"}), ("integrated2", "treated_region_covars", {}),
                                      ("integrated", "treated_region_covars", {})]:
        rows = getattr(full, plot_type)
        rows = rows[(rows[key] == "s05") & ((rows["ccc"] == "hom") if "ccc" in rows else True)]
        delta = {(row.region, row.period): row.delta for row in rows.itertuples()}
        separate = plot_layout(full, plot_type=plot_type, controls="separate", treated_regions="s05", **arguments)
        assert separate.panels == ["s05 (treated 2007)"] and set(separate.series["group"]) == {"s05", *NEVER_TREATED}
        if plot_type != "integrated":
            # each line goes through zero in the pre-treatment period
            delta.update({(r, 5): 0.0 for r in ["s05", *NEVER_TREATED]})
        points = {(row.group, row.x): row.y for row in separate.series.itertuples()}
        assert points == delta
        assert all((row.role == "treated") == (row.group == "s05") for row in separate.series.itertuples())


# Drawing


@pytest.fixture
def pyplot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    yield plt
    plt.close("all")


def test_every_kind_of_plot_is_drawn(full_notyet, pyplot, tmp_path):
    cases = [({}, 5), (dict(plot_type="event"), 6),
             (dict(plot_type="event", ccc=["none", "int"], treated_regions=["s01", "s03", "s05"], window=(-3, 2), groupmin=2), 2),
             (dict(plot_type="event", ccc="hom", window=(1, 4), groupmin=5), 1),     # an interval in a single period
             (dict(plot_type="conditional", treated_regions="s03", ccc="hom"), 1), (dict(facet="region", ccc="add"), 5),
             (dict(facet="region", ccc=["hom", "add"], treated_regions=["s01", "s04", "s05"]), 6),
             (dict(facet="region", ccc="region", controls="separate", weights=False), 5),
             (dict(plot_type="conditional2", ccc="time", controls="separate", treated_regions="s04"), 1),
             (dict(plot_type="conditional2", treated_regions=["s01", "s04"]), 10), (dict(plot_type="integrated"), 5),
             (dict(plot_type="integrated2", controls="separate", weights=False, treated_regions=["s03", "s02"]), 2)]
    for i, (arguments, n_panels) in enumerate(cases):
        figure = full_notyet.plot(**arguments)
        assert isinstance(figure, pyplot.Figure)
        assert len([ax for ax in figure.axes if ax.get_visible() and ax.lines]) == n_panels and len(figure.legends) == 1
        figure.savefig(tmp_path / f"{i}.png")
        assert (tmp_path / f"{i}.png").stat().st_size > 5000
        pyplot.close(figure)


def texts(figure):
    return [text.get_text() for text in figure.texts] + ([figure._suptitle.get_text()] if figure._suptitle else [])


def test_titles_size_and_theme(full, pyplot):
    title = "Conditional parallel trends: changes since the pre-treatment period"
    drawn = texts(full.plot(plot_type="conditional2", ccc="hom"))
    assert title in drawn and 'ccc = "hom"' in drawn
    drawn = texts(full.plot(plot_type="conditional2", ccc="hom", title="Mine"))
    assert "Mine" in drawn and 'ccc = "hom"' not in drawn
    assert not any(text.startswith("Integrated") for text in texts(full.plot(plot_type="integrated2", title="")))
    before = dict(pyplot.rcParams)
    figure = full.plot(plot_type="integrated", ncols=1, size=(6, 13), title="", theme={"font.size": 8})
    assert tuple(figure.get_size_inches()) == (6, 13) and dict(pyplot.rcParams) == before
    with pytest.raises(DiDIntError, match="'ncols' must be"):
        full.plot(ncols=0)


def test_every_coloured_line_can_be_told_from_the_others():
    pytest.importorskip("matplotlib")
    from didintpy.draw_plot import series_color, series_linestyle
    looks = [(series_color(i), series_linestyle(i)) for i in range(1, 49)]
    assert len(set(looks)) == 48 and len({color for color, _ in looks[:16]}) == 16 and len({style for _, style in looks[:16]}) == 1
