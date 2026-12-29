"""construct_diff_df and edge_case_se on a small hand-built design with two cohorts: A treated in 2005, B in 2007, C and D
never treated, periods 2003-2008. Every lambda and every cell size is distinct, so that a row computed at the wrong cell
cannot match the hand-computed value by accident."""

from datetime import date

import numpy as np
import pytest
from hand_built import CELLS, Y, lambda_index, lambda_of, n_of, run_construct_diff_df
from helpers import est


def matches_hand_computation(row):
    return (row.diff == pytest.approx(lambda_of(row.region, row.t) - lambda_of(row.region, row.g1))
            and row.n == n_of(row.region, row.t) + n_of(row.region, row.g1) and row.n_t == n_of(row.region, row.t)
            and (row.index_g1, row.index_t) == (lambda_index(row.region, row.g1), lambda_index(row.region, row.t)))


def cells_of(rows):
    return {(row.t, row.g1) for row in rows.itertuples()}


def test_ri_diff_df_rows_are_computed_at_their_own_cell():
    diff_df, ri_diff_df = run_construct_diff_df(False)

    # A's placebo rows are B's cohort cells and vice versa
    a_rows, b_rows = (ri_diff_df[ri_diff_df["region"] == r] for r in "AB")
    assert cells_of(a_rows) == {(Y(2007), Y(2006)), (Y(2008), Y(2006))}
    assert cells_of(b_rows) == {(Y(year), Y(2004)) for year in range(2005, 2009)}
    assert set(a_rows["treated_time"]) == {Y(2007)} and set(b_rows["treated_time"]) == {Y(2005)}

    # A few rows checked by hand: lambda_{A,2007} - lambda_{A,2006} = 25 - 16, and so on
    a_2007 = a_rows[a_rows["t"] == Y(2007)].iloc[0]
    assert (a_2007["diff"], a_2007["n"], a_2007["n_t"]) == (9.0, (2 + 5) + (2 + 4), 2 + 5)
    b_2005 = b_rows[b_rows["t"] == Y(2005)].iloc[0]
    assert (b_2005["diff"], b_2005["n"]) == (9.0 - 4.0, (4 + 3) + (4 + 2))
    assert b_rows[b_rows["t"] == Y(2008)].iloc[0]["diff"] == 36.0 - 4.0

    # Every row of both tables matches the hand computation
    assert all(map(matches_hand_computation, ri_diff_df.itertuples()))
    assert all(map(matches_hand_computation, diff_df.itertuples()))


def test_use_pre_controls_moves_the_not_yet_treated_rows_into_diff_df():
    diff_df, ri_diff_df = run_construct_diff_df(True)

    # B is not yet treated in 2005 and 2006, so it is a control in A's cells at those t
    b_controls = diff_df[(diff_df["region"] == "B") & (diff_df["treat"] == 0)]
    assert cells_of(b_controls) == {(Y(2005), Y(2004)), (Y(2006), Y(2004))}
    # B's rows at t >= 2007 in A's cells stay placebo-only
    assert set(ri_diff_df.loc[ri_diff_df["region"] == "B", "t"]) == {Y(2007), Y(2008)}
    assert all(map(matches_hand_computation, diff_df.itertuples()))
    assert all(map(matches_hand_computation, ri_diff_df.itertuples()))


def test_cells_are_numbered_in_the_order_of_region_and_period():
    assert len(CELLS) == 24
    assert [CELLS.row(r, Y(year)) for r in "ABCD" for year in range(2003, 2009)] == list(range(24))
    assert CELLS.row("E", Y(2003)) == -1 and CELLS.row("A", date(2020, 1, 1)) == -1


def test_edge_case_se_equals_the_delta_method_se_with_nonzero_covariances():
    # Var(ATT) for ATT = (lambda_{r,t} - lambda_{r,g1}) - (lambda_{c,t} - lambda_{c,g1}) is a' V a with
    # a = (-1, 1, 1, -1) on (r g1, r t, c g1, c t). A dense V makes every covariance across regions
    # nonzero, as under ccc = "hom" or "time".
    M = np.array([[1.0, 0.2, 0.1, 0.3], [0.4, 1.5, 0.2, 0.1], [0.3, 0.1, 1.2, 0.5], [0.2, 0.3, 0.4, 0.9]])
    V, a = M @ M.T, np.array([-1.0, 1.0, 1.0, -1.0])
    treated, control = (0, 1), (2, 3)     # (g1, t) of the treated and of the control region
    assert est.edge_case_se([treated, control], V) == pytest.approx(np.sqrt(a @ V @ a))
    assert est.edge_case_se([control, treated], V) == pytest.approx(np.sqrt(a @ V @ a))
