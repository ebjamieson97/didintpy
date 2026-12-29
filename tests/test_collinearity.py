"""Collinear covariates in the first stage.

Under ccc = "hom", "region", "time" and "int", a covariate that is a linear combination of covariates listed before it is
dropped wherever the slopes are estimated, and the regular and the edge-case procedure use the same covariates. Under
"hom", "region" and "time" a warning names the dropped covariates. Under "int" a warning is given only for the ATT(r,t)'s
that depend on a dropped covariate. Under ccc = "add" no covariate is dropped, and a warning is given if the ATTs depend on
which least-squares solution of the first stage is used."""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import *

IN_CELL = ((PANEL["region"] == "s06") & (PANEL["year"] == 2005)).to_numpy()
NUMBER = PANEL["region"].str[1:].astype(int)


def dropped_warnings(messages):
    return [m for m in messages if "were dropped" in m or 'ccc = "int"' in m]


def rank_warnings(messages):
    return [m for m in messages if "has rank" in m]


def messages_of(data=PANEL, **kwargs):
    return warnings_of(didint, "y", "region", "year", data, **{"treated_regions": TREATED, "treatment_times": TIMES, "nperm": 9,
                                                               "seed": 1234, **kwargs})


def by_cell(fit, values):
    """Rows of a first-stage array by (region, year)."""
    cells = fit.cells
    return {(cells.regions[j], cells.periods[t].year): value for j, t, value in zip(cells.region, cells.period, values)}


def two_by_two_panel(scale=1):
    # 2 regions x 2 periods with 20 observations per cell, region A treated in 2002 (common adoption, where the ATT
    # is the difference in differences of the four lambdas), and x2 = 2 x1 + c_{r,t} with c = (0, 1, 3, -2): after
    # demeaning within cells x2 is exactly 2 x1, but the two covariates differ by constants that are not additive in
    # region and period
    shift = {("A", 2001): 0.0, ("A", 2002): 1.0, ("B", 2001): 3.0, ("B", 2002): -2.0}
    rows = []
    for region, year in shift:
        for _ in range(20):
            i = len(rows) + 1
            x1 = 2 * math.sin(12.9898 * i) + (region == "A") + 0.5 * (year == 2002)
            y = (1 + (region == "A") + 0.4 * (year == 2002) + 0.7 * x1 + 0.5 * (region == "A" and year == 2002)
                 + 0.3 * math.sin(78.233 * i))
            rows.append((region, year, x1, scale * (2 * x1 + shift[region, year]), y))
    return pd.DataFrame(rows, columns=["region", "year", "x1", "x2", "y"])


@pytest.mark.parametrize("ccc", ["hom", "region", "time", "int"])
def test_a_covariate_collinear_with_another_up_to_cell_specific_constants(ccc):
    two = dict(treated_regions="A", treatment_times=2002, ccc=ccc)

    def agg(covariates, scale=1, **kwargs):
        return run(two_by_two_panel(scale), covariates=covariates, **two, **kwargs).agg

    # x2 is dropped: the estimates are those with x1 alone, whatever the units of x2
    base = agg(["x1", "x2"])["att"]
    assert np.isfinite(base[0]) and close(base, agg(["x1"])["att"])
    for scale in (10, 100):
        assert close(agg(["x1", "x2"], scale)["att"], base)
    # The order of the covariates decides which one is dropped, and the estimate differs
    reverse = agg(["x2", "x1"])["att"]
    assert close(reverse, agg(["x2"])["att"]) and abs(reverse[0] - base[0]) > 1e-3

    # One warning, which names the dropped covariate
    messages = dropped_warnings(messages_of(two_by_two_panel(), covariates=["x1", "x2"], **two))
    assert len(messages) == 1 and "x2" in messages[0] and "x1" not in messages[0]
    assert "order in which they are entered in 'covariates'" in messages[0]

    # The edge-case procedure uses the same covariates: the same ATT, and its standard error is computed, equal to
    # the one with x1 alone
    edge = agg(["x1", "x2"], edgecase=True)
    assert close(edge["att"], base) and edge["se"][0] > 0
    assert close(edge["se"], agg(["x1"], edgecase=True)["se"], rtol=1e-8)
    for scale in (1, 10, 100):
        regular, edgecase = (quietly(first_stage_of, two_by_two_panel(scale), ccc, ["x1", "x2"], edgecase=e) for e in (False, True))
        assert np.allclose(edgecase[0]["lambda"], regular[0]["lambda"], atol=1e-10)
        assert np.array_equal(edgecase[2].slopes, regular[2].slopes) and (regular[2].slopes[:, 1] == 0).all()


# Aggregate ATT, cohort ATTs and the standard error of the aggregate ATT, stored
STORED = {
    "hom": (0.32255093073673835, [0.4064516769203454, 0.3608603795575715, -0.1861596066093344], 0.08964016312937668),
    "region": (0.32434005687427997, [0.4118183131818078, 0.35860275841851486, -0.18725819074089992], 0.09095480699246158),
    "time": (0.34692742156698286, [0.40656155496421037, 0.3534909673855189, 0.05376169718720666], 0.055297047869979285),
    "add": (0.3455123412203705, [0.40744108833446363, 0.34248610921914313, 0.07364763960166432], 0.05414024433071098),
    "int": (0.30545835353863815, [0.3437628706680567, 0.3432756093706496, 0.005918601091867316], 0.05092743240024002)}


@pytest.mark.parametrize("ccc", STORED)
def test_without_collinear_covariates(ccc):
    agg_att, att_cohort, se = STORED[ccc]
    result = run(ccc=ccc, covariates=COVARIATES)
    assert close(result.agg["att"], [agg_att], rtol=1e-9, atol=0) and close(result.agg["se"], [se], rtol=1e-9, atol=0)
    assert close(result.sub["att"], att_cohort, rtol=1e-9, atol=0)
    # No covariate is dropped as collinear, and "add" finds no rank deficiency beyond the expected one. Under "int"
    # one cell cannot use x2, which is binary and takes a single value there, and the ATT(r,t)'s that use that cell
    # are reported.
    messages = messages_of(ccc=ccc, covariates=COVARIATES)
    messages = dropped_warnings(messages) + rank_warnings(messages)
    if ccc == "int":
        assert len(messages) == 1 and "6 ATT(r,t) estimates rest on the assumption" in messages[0]
        # x2 does not vary in that cell: only that reason is given, without the sentence on order
        assert "certain region-period cells: x2." in messages[0] and "x1" not in messages[0]
        assert "These covariates do not vary within those cells, so" in messages[0]
        assert "collinear" not in messages[0] and "order" not in messages[0]
    else:
        assert messages == []


def dropped_effects(data, covariates):
    # Under ccc = "int": the ATT(r,t)'s that depend on a covariate dropped from a cell's regression, as tuples
    # (treated region, year of t, region of the cell, year of the cell, covariates)
    lambda_df, _, fit = first_stage_of(data, "int", covariates)
    diff_df, _ = long_differences(data, lambda_df, fit.cells)
    cells = fit.cells
    return [(e.region, e.t.year, cells.regions[cells.region[e.cell]], cells.periods[cells.period[e.cell]].year, e.covariates)
            for e in est.dropped_covariate_effects(fit, diff_df)]


def test_int_drops_the_covariate_listed_last_in_a_cell():
    # x2 is an exact linear function of x1 in one cell, with a much smaller scale than x1
    small = PANEL.assign(x2=np.where(IN_CELL, 2 + 0.01 * PANEL["x1"], PANEL["x2"]))
    result = run(small, covariates=["x1", "x2"])
    assert close(result.agg["att"], [0.3055077428073193], rtol=1e-9, atol=0)
    assert close(result.sub["att"], [0.343887425165474, 0.3432365661247329, 0.005918601091867316], rtol=1e-9, atol=0)

    # With a larger scale than x1 it is still x2 that is dropped in that cell, and with the covariates listed the
    # other way round it is x1. Elsewhere both covariates are kept.
    large = PANEL.assign(x2=np.where(IN_CELL, 2 + 3 * PANEL["x1"], PANEL["x2"]))

    def slopes(data, covariates):
        fit = first_stage_of(data, "int", covariates)[2]
        return by_cell(fit, fit.slopes)

    cell = ("s06", 2005)
    ours, unchanged = slopes(large, ["x1", "x2"]), slopes(PANEL, ["x1", "x2"])
    assert ours[cell][0] != 0 and ours[cell][1] == 0 and unchanged[cell][1] != 0
    assert all((ours[key] == unchanged[key]).all() for key in ours if key != cell)
    reverse = slopes(large, ["x2", "x1"])
    assert reverse[cell][0] != 0 and reverse[cell][1] == 0

    # The first stage itself does not warn. The ATT(r,t)'s that depend on the dropped covariate are those that use
    # the cell: s06 is a control, in period 2005 for the 2004 cohort and in the base period 2005 of the 2006 cohort.
    assert warnings_of(first_stage_of, large, "int", ["x1", "x2"]) == []

    def effects(data, covariates):
        return [effect for effect in dropped_effects(data, covariates) if effect[2:4] == cell]

    found = effects(large, ["x1", "x2"])
    assert {e[:2] for e in found} == {("s01", 2005), ("s02", 2005)} | {(r, year) for r in ("s03", "s04") for year in (2006, 2007, 2008)}
    assert all(e[4] == ["x2"] for e in found) and all(e[4] == ["x1"] for e in effects(large, ["x2", "x1"]))
    assert effects(PANEL, ["x1", "x2"]) == []
    # Rescaling x2 changes nothing
    rescaled = large.assign(x2=1000 * large["x2"])
    assert close(table(rescaled, covariates=["x1", "x2"])["att_cohort"], table(large, covariates=["x1", "x2"])["att_cohort"])

    # A factor whose reference category "u" does not occur in one cell: the dummies of "v" and "w" add up to one
    # there, and the dummy listed last ("w") is dropped in that cell only
    categories = np.array(["u", "v", "w"])[np.arange(1, len(PANEL) + 1) % 3]
    categories[IN_CELL] = np.array(["v", "w", "w"])[np.arange(1, IN_CELL.sum() + 1) % 3]
    factor = PANEL.assign(cat=categories, cat_v=categories == "v", cat_w=categories == "w")
    ours = slopes(factor, ["cat_v", "cat_w"])
    assert ours[cell][0] != 0 and ours[cell][1] == 0 and all((ours[key] != 0).all() for key in ours if key != cell)
    messages = dropped_warnings(messages_of(factor, covariates=["cat"], ref={"cat": "u"}))
    assert len(messages) == 1 and "cells: cat_w." in messages[0] and "cat_v" not in messages[0]
    assert "are collinear with other covariates within those cells, so" in messages[0]
    assert "order in which they are entered in 'covariates'" in messages[0]

    # A cell with fewer observations than covariates plus one keeps at most (observations - 1) covariates, the ones
    # listed first
    tiny = PANEL[~IN_CELL | (np.cumsum(IN_CELL) <= 2)].assign(x3=PANEL["x1"] ** 2)
    ours = slopes(tiny, ["x1", "x2", "x3"])
    assert ours[cell][0] != 0 and (ours[cell][1:] == 0).all()


def test_covariates_without_within_cell_variation_are_dropped():
    # A covariate measured at the region-period level, which is not collinear with another covariate
    number = PANEL.groupby(["region", "year"], sort=False).ngroup() + 1
    panel = PANEL.assign(unemp=[round(3 + 6 * abs(math.sin(12.9898 * i)), 1) for i in number])
    for ccc in ("hom", "region", "time", "int"):
        # unemp has slope 0 everywhere, and the other slopes are those without it
        slopes = quietly(first_stage_of, panel, ccc, ["x1", "unemp", "x2"])[2].slopes
        without = quietly(first_stage_of, panel, ccc, ["x1", "x2"])[2].slopes
        assert (slopes[:, 1] == 0).all() and np.allclose(slopes[:, [0, 2]], without, atol=1e-10)
        # Under "hom", "region" and "time" the cell dummies absorb it: no warning
        if ccc != "int":
            assert dropped_warnings(messages_of(panel, ccc=ccc, covariates=["x1", "unemp", "x2"])) == []
    # Under "int" every cell other than the treated one is evaluated at the treated cell's covariate means, where
    # unemp takes another value: the ATT(r,t)'s depend on it
    names = {cov for effect in dropped_effects(panel, ["x1", "unemp", "x2"]) for cov in effect[4]}
    assert "unemp" in names and "x1" not in names


def test_the_pruning_rule():
    # A column of zeros is neither kept nor reported as collinear
    X = np.array([[1.0, -1, 2, -2], [0, 0, 0, 0], [2, -2, 4, -4], [1, 1, -1, -1]]).T

    def pruned(X):
        basis = first.prune_covariate_columns(X)
        return np.flatnonzero(basis.kept[0]).tolist(), np.flatnonzero(basis.collinear[0]).tolist()

    assert pruned(X) == ([0, 3], [2])
    # ... and the rule does not depend on the units of the columns
    assert pruned(X * [1e-6, 1.0, 1e6, 1e3]) == ([0, 3], [2])
    # A column that is nearly, but not within the tolerance, a combination of others is kept
    assert pruned(np.column_stack([X[:, 0], X[:, 0] + 1e-5 * X[:, 3]])) == ([0, 1], [])
    assert pruned(np.column_stack([X[:, 0], X[:, 0] + 1e-9 * X[:, 3]])) == ([0], [1])
    # Several blocks at once give what each gives alone
    both = first.prune_covariate_columns(np.vstack([X, X[:, ::-1]]), np.repeat([0, 1], 4))
    assert both.kept.tolist() == [[True, False, False, True], [True, True, False, False]]

    # The basis of what a cell leaves undetermined: a unit vector for a column of zeros, and the coefficients of the
    # linear combination for a collinear column
    basis = first.prune_covariate_columns(X)
    null_space = first.null_space_basis(basis.R[0], basis.kept[0])
    assert np.allclose(null_space, [[0, -2], [1, 0], [0, 1], [0, 0]], atol=1e-12) and np.abs(X @ null_space).max() < 1e-12


def test_int_warns_only_when_a_dropped_covariate_changes_an_att():
    # A cell's slopes are evaluated at the covariate means of the treated cell. A covariate dropped from the cell's
    # regression matters only if those means lie outside what the cell's own data determine. x1 varies in every cell;
    # z is added to it.
    def int_warnings(data, covariates=("x1", "z")):
        return [m for m in messages_of(data, covariates=list(covariates)) if 'ccc = "int"' in m]

    without_z = table(agg="rgt", covariates=["x1"])["att_rgt"]
    n_att = len(without_z)
    assert dropped_effects(PANEL, ["x1"]) == [] and int_warnings(PANEL, ["x1"]) == []

    # A covariate with the same value in every cell: dropped everywhere, but no ATT(r,t) depends on it
    same = PANEL.assign(z=4.0)
    assert dropped_effects(same, ["x1", "z"]) == [] and int_warnings(same) == []
    assert close(table(same, agg="rgt", covariates=["x1", "z"])["att_rgt"], without_z)

    # ... and one that takes a different value in every cell: every ATT(r,t) depends on it
    differ = PANEL.assign(z=PANEL["year"] - 2000.0 + NUMBER)
    effects = dropped_effects(differ, ["x1", "z"])
    assert len({e[:2] for e in effects}) == n_att and all(e[4] == ["z"] for e in effects)
    # the treated cell itself is evaluated at its own means and is never listed
    assert not any(e[:2] == e[2:4] for e in effects)
    message, = int_warnings(differ)
    assert f"{n_att} ATT(r,t) estimates rest on the assumption" in message
    assert "cells: z." in message and "do not vary within those cells, so" in message and "x1" not in message
    assert message.endswith(" ATT(r,t)'s affected, by region and period: s01 (2004 to 2008); s02 (2004 to 2008); s03 (2006 to 2008); "
                            "s04 (2006 to 2008); s05 (2007 to 2008).")

    # A covariate that only depends on the period: the cells of period t share the treated cell's value, the cells
    # of the base period do not
    effects = dropped_effects(PANEL.assign(z=PANEL["year"].astype(float)), ["x1", "z"])
    assert effects and all(e[3] != e[1] for e in effects)

    # Collinear covariates whose relation also holds at the treated cell's means: no warning, whatever the units and
    # however large the constant
    for slope, constant in [(2.0, 3.0), (2000.0, 3.0), (2.0, 1e6)]:
        holds = PANEL.assign(z=slope * PANEL["x1"] + constant)
        assert dropped_effects(holds, ["x1", "z"]) == [] and int_warnings(holds) == []

    # Collinear within every cell, but with a constant that differs from cell to cell: the relation does not hold at
    # the treated cell's means, and the covariate listed last is named
    breaks = PANEL.assign(z=2 * PANEL["x1"] + np.sin(PANEL["year"] + 3 * NUMBER))
    effects = dropped_effects(breaks, ["x1", "z"])
    assert len({e[:2] for e in effects}) == n_att and all(e[4] == ["z"] for e in effects)
    assert all(e[4] == ["x1"] for e in dropped_effects(breaks, ["z", "x1"]))
    message, = int_warnings(breaks)
    assert f"{n_att} ATT(r,t) estimates rest on the assumption" in message and "cells: z." in message
    assert "are collinear with other covariates within those cells" in message
    # With both reasons (x2 does not vary in one cell of the panel), both are given and the covariates are listed in
    # the order of 'covariates'
    message, = int_warnings(breaks, ["x1", "x2", "z"])
    assert "cells: x2, z." in message and "order in which they are entered in 'covariates'" in message
    assert "do not vary within those cells or are collinear with other covariates there" in message


# A covariate that varies within every cell and is not related to x1
NOISE = 2 * np.sin(12.9898 * np.arange(1, len(PANEL) + 1))


def att_of_moved_solution(data, covariates, move):
    # The ATT(r,t)'s of another least-squares solution of the first stage under "add": the package's solution with
    # `move[region]` added to the slopes of that region. The move must leave every fitted value unchanged (checked
    # here), so both solutions fit equally well.
    lambda_df, _, fit = quietly(first_stage_of, data, "add", covariates)
    observations, cells = observations_of(data, covariates), fit.cells
    moved = np.array([move.get(r, np.zeros(len(covariates))) for r in cells.regions])[cells.region]
    demeaned = observations.X - fit.xbar[observations.cell]
    assert np.abs(np.sum(moved[observations.cell] * demeaned, axis=1)).max() < 1e-8
    moved_lambdas = lambda_df.assign(**{"lambda": lambda_df["lambda"] - np.sum(moved * fit.xbar, axis=1)})
    diff_df, _ = long_differences(data, moved_lambdas, cells)
    return numbers(est.build_att_rt(diff_df, "both", "hc1")["att"])


def test_add_with_rank_deficiency_beyond_the_split_between_regions_and_periods():
    def warned(data, covariates=("x1", "z")):
        messages = messages_of(data, ccc="add", covariates=list(covariates))
        assert dropped_warnings(messages) == []
        return rank_warnings(messages)

    def atts(data, covariates=("x1", "z")):
        return numbers(table(data, ccc="add", agg="rgt", covariates=list(covariates))["att_rgt"])

    def with_z(z):
        return PANEL.assign(z=np.asarray(z, dtype=float))

    assert np.allclose(att_of_moved_solution(PANEL, COVARIATES, {}), atts(PANEL, COVARIATES), atol=1e-10)
    # Well-behaved covariates: no warning
    assert warned(PANEL, COVARIATES) == [] and warned(with_z(NOISE)) == []

    # A covariate that is constant within the cells of one region and over time. That region's slope is not
    # determined, and any value of it shifts all of the region's lambdas by the same amount, which cancels in its
    # long differences: the lambdas are not unique, the ATTs are, and nothing is said. This holds for a treated
    # region and for a control region.
    for region in ("s01", "s07"):
        flat = with_z(np.where(PANEL["region"] == region, 5.0, NOISE))
        assert quietly(first_stage_of, flat, "add", ["x1", "z"])[2].lambda_shifts != []
        assert warned(flat) == []
        # another solution, with any slope of z in that region, gives the same ATTs
        assert np.allclose(att_of_moved_solution(flat, ["x1", "z"], {region: np.array([0.0, 1.0])}), atts(flat), atol=1e-10)

    # A covariate that is constant within each cell of one region but changes over time: the lambdas of that region
    # shift by different amounts, and the ATTs depend on the solution
    moving = with_z(np.where(PANEL["region"] == "s07", (PANEL["year"] - 2000.0) ** 2, NOISE))
    message, = warned(moving)
    assert "ATT estimates are affected" in message and "Covariates involved: z." in message
    assert np.abs(att_of_moved_solution(moving, ["x1", "z"], {"s07": np.array([0.0, 1.0])}) - atts(moving)).max() > 1e-3

    # A covariate without any within-cell variation that differs across periods
    cell_level = with_z(PANEL["year"])
    message, = warned(cell_level)
    assert "ATT estimates are affected" in message
    # ... and one that is the same in every cell: it shifts the lambdas by amounts that are additive in region and
    # period, so the ATTs are unaffected
    constant = with_z(np.full(len(PANEL), 4.0))
    assert warned(constant) == [] and np.allclose(atts(constant), atts(PANEL, ["x1"]), atol=1e-10)

    # Covariates that are collinear within cells: unaffected if the relation is the same everywhere (z = 2 x1 + 3, so
    # moving a region's slopes by (-2, 1) fits equally well), affected if its constant differs from cell to cell
    along = {"s07": np.array([-2.0, 1.0])}
    same_relation = with_z(2 * PANEL["x1"] + 3)
    assert warned(same_relation) == []
    assert np.allclose(att_of_moved_solution(same_relation, ["x1", "z"], along), atts(same_relation), atol=1e-10)
    cell_constants = with_z(2 * PANEL["x1"] + np.sin(PANEL["year"] + 3 * NUMBER))
    message, = warned(cell_constants)
    assert "ATT estimates are affected" in message
    assert np.abs(att_of_moved_solution(cell_constants, ["x1", "z"], along) - atts(cell_constants)).max() > 1e-3
    # ... also when the covariate has a large mean, so that demeaning leaves rounding error of about 1e-10 of its
    # size: the rank is decided by the same relative tolerance as the pruning rule, the covariate counts as
    # collinear, and the estimates do not depend on the order of the rows
    large_mean = with_z(2 * PANEL["x1"] + 1e6)
    assert warned(large_mean) == [] and np.allclose(atts(large_mean), atts(PANEL, ["x1"]), rtol=1e-7, atol=1e-9)
    reordered = large_mean.sample(frac=1, random_state=1)
    assert np.allclose(atts(reordered), atts(large_mean), rtol=1e-7, atol=1e-9)

    # The warning is given once, and not again by the true jackknife's re-estimations
    assert len(rank_warnings(messages_of(cell_level, ccc="add", covariates=["x1", "z"], truejack=True))) == 1

    # didint_plot() shows the lambdas themselves and says when they are not uniquely determined
    def plot_warnings(data):
        return rank_warnings(warnings_of(didint_plot, "y", "region", "year", data, treated_regions=TREATED, treatment_times=TIMES,
                                         ccc="add", covariates=["x1", "z"]))

    assert plot_warnings(with_z(NOISE)) == []
    message, = plot_warnings(cell_level)
    assert "not uniquely determined" in message


def test_additive_att_shifts():
    # A shift that is the same in every period of a region cancels, and a shift of a control's lambda in period t
    # moves the ATTs of that period by its share of the control weights
    lambda_df, _, fit = first_stage_of(PANEL, "add", ["x1"])
    diff_df, _ = long_differences(PANEL, lambda_df, fit.cells)
    by_region = lambda_df["region"].map({"s07": 3.0, "s01": -2.0}).fillna(0.0).to_numpy()
    assert np.abs(est.additive_att_shifts(by_region[:, None], diff_df, "both")).max() < 1e-12
    in_2006 = date(2006, 1, 1)
    one_cell = ((lambda_df["region"] == "s07") & (lambda_df["time"] == in_2006)).to_numpy(dtype=float)
    changes = est.additive_att_shifts(one_cell[:, None], diff_df, "none")[:, 0]
    # s07 is a control: period 2006 is t for the ATT(r,2006)'s and the base period of the 2007 cohort
    treated = diff_df[diff_df["treat"] == 1]
    expected = np.where(treated["t"] == in_2006, -1 / 7, np.where(treated["g1"] == in_2006, 1 / 7, 0.0))
    assert np.allclose(changes, expected, atol=1e-12)


def test_add_in_a_panel_that_falls_apart():
    # The expected rank allows for groups of regions observed in disjoint sets of periods: one rank less per
    # covariate and group
    def components(cells):
        data = pd.DataFrame(cells, columns=["region", "year"]).assign(y=0.0)
        return first.count_panel_components(observations_of(data).cells)

    assert components([("A", 2001), ("A", 2002), ("B", 2001), ("B", 2002)]) == 1
    assert components([("A", 2001), ("A", 2002), ("B", 2002), ("C", 2003), ("C", 2004)]) == 2
    assert components([("A", 2001), ("B", 2002), ("C", 2003)]) == 3
    split = PANEL[(PANEL["region"] <= "s06") == (PANEL["year"] <= 2004)]
    assert warnings_of(first_stage_of, split, "add", COVARIATES) == []
    assert first_stage_of(split, "add", COVARIATES)[2].lambda_shifts == []


@pytest.mark.parametrize("ccc", ["hom", "time"])
def test_the_true_jackknife_prunes_anew_without_repeating_warnings(ccc):
    # x3 is collinear with x1 within cells; each jackknife replicate drops it as the full sample does, so the
    # jackknife standard error is the one with x1 alone
    panel = PANEL.assign(x3=2 * PANEL["x1"] + np.sin(PANEL["year"] + 3))
    assert len(dropped_warnings(messages_of(panel, ccc=ccc, covariates=["x1", "x3"], truejack=True))) == 1
    with_x3, only_x1 = (run(panel, ccc=ccc, covariates=covariates, truejack=True).agg for covariates in (["x1", "x3"], ["x1"]))
    assert close(with_x3["att"], only_x1["att"], rtol=1e-9) and close(with_x3["jknife_se"], only_x1["jknife_se"], rtol=1e-8)


def test_add_equals_the_regression_with_dummies_when_cells_have_fewer_observations_than_covariates():
    # Three observations per cell and four covariates: demeaning leaves at most two directions per cell, and what is left
    # of the other covariates is rounding error, which must not enter the slopes
    rng = np.random.default_rng(20)
    regions, years, covariates = [f"r{i:02d}" for i in range(1, 13)], range(2001, 2007), ["v1", "v2", "v3", "v4"]
    data = pd.DataFrame([(r, t) for r in regions for t in years for _ in range(3)], columns=["region", "year"])
    for v in covariates:
        data[v] = rng.normal(5, 1, len(data))
    data["y"] = rng.normal(size=len(data)) + data["v1"] - data["v3"]
    cells = pd.get_dummies(data["region"] + " " + data["year"].astype(str), dtype=float)
    groups = pd.get_dummies(data[["region", "year"]].astype(str), dtype=float).to_numpy()
    design = np.hstack([cells.to_numpy()] + [data[[v]].to_numpy() * groups for v in covariates])
    lambdas = dict(zip(cells.columns, np.linalg.lstsq(design, data["y"].to_numpy(), rcond=1e-10)[0]))

    def change(r, t):
        return lambdas[f"{r} {t}"] - lambdas[f"{r} 2003"]

    expected = [change("r01", t) - np.mean([change(r, t) for r in regions[2:]]) for t in (2004, 2005, 2006)]
    result = didint("y", "region", "year", data, treated_regions=["r01", "r02"], treatment_times=[2004, 2005], covariates=covariates,
                    ccc="add", weighting="none", agg="rgt", nperm=9, seed=1)
    assert np.allclose(result.att_rt.loc[result.att_rt["region"] == "r01", "att"].astype(float), expected, rtol=1e-9)
