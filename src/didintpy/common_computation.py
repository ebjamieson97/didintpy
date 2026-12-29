###########################################################################################
# common_computation.py: the first stage, shared by didint() and didint_plot()            #
#                                                                                         #
#   Section 1: Least squares and HC covariance estimators                                 #
#   Section 2: The observations and their region-period cells                             #
#   Section 3: First-stage results beyond the lambdas (CovariateFit)                      #
#   Section 4: The first stage: lambda_{r,t} for every region and period                  #
#   Section 5: The first stage with covariances, for edge-case standard errors            #
#                                                                                         #
# The first stage of DID-INT (Karim & Webb 2026, eq. 45) is the regression                #
#   Y_i = sum_{r,t} lambda_{r,t} I(r,t) + f(X_i) + e_i,                                   #
# where I(r,t) marks the observations of region r in period t (a "cell") and f(X) is      #
# linear in the covariates with slopes that are common to all cells ("hom"), vary by      #
# region ("region"), by period ("time"), by region plus period ("add") or by cell ("int").#
# lambda_{r,t} is the covariate-adjusted mean outcome of the cell.                        #
###########################################################################################

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ._messages import join, warn
from .date_helpers import to_dates

# An estimate that is not available, as opposed to NaN, the result of an undefined calculation
missing = pd.NA


def ismissing(value):
    return value is missing


###########################################################################################
# Section 1: Least squares and HC covariance estimators                                   #
###########################################################################################

def safe_solve(X, Y):

    # Least-squares coefficients of Y on X, or missing (with a warning) if they cannot be
    # computed. Only failures of the linear algebra are turned into missing; anything else
    # (such as running out of memory) is an error.
    try:
        return np.linalg.lstsq(X, Y, rcond=None)[0]
    except np.linalg.LinAlgError as error:
        warn(str(error))
        return missing


def compute_hc_covariance(X, resid, hc):

    # Heteroskedasticity-consistent covariance matrix of least-squares coefficients,
    # (X'X)^-1 X' Omega X (X'X)^-1 with Omega diagonal: HC0 (White 1980), HC1-HC3 (MacKinnon &
    # White 1985) or HC4 (Cribari-Neto 2004)
    n, k = X.shape
    XXinv = np.linalg.inv(X.T @ X)

    # Leverages (the diagonal of the hat matrix X(X'X)^-1 X'), needed for HC2/HC3/HC4
    h = np.sum((X @ XXinv) * X, axis=1) if hc in ("hc2", "hc3", "hc4") else None

    omega_diag = hc_omega(resid**2, h, n, k, hc)
    return XXinv @ (X.T @ (omega_diag[:, None] * X)) @ XXinv


def hc_omega(squared_resid, h, n, k, hc):

    # Diagonal of Omega, from the squared residuals and the leverages h
    with np.errstate(all="ignore"):
        if hc == "hc0":
            return squared_resid
        if hc == "hc1":
            return (n / (n - k)) * squared_resid
        if hc == "hc2":
            omega_diag = squared_resid / (1 - h)
        elif hc == "hc3":
            omega_diag = squared_resid / (1 - h) ** 2
        else:
            delta = np.minimum(4, h / np.mean(h))
            # Rounding can put a leverage of 1 slightly above 1; without the maximum, the
            # negative base raised to a non-integer power would be undefined
            omega_diag = squared_resid / np.maximum(1 - h, 0.0) ** delta

    # A row with leverage 1 (such as the single treated row of an ATT(r,t) regression) leaves
    # HC2-HC4 undefined. Rounding can put h a hair below 1 and turn 0/0 into an arbitrary
    # finite number, so such rows are set to NaN and the SE is NaN.
    omega_diag[h > 1 - 1e-10] = np.nan
    return omega_diag


###########################################################################################
# Section 2: The observations and their region-period cells                               #
###########################################################################################

class Cells:

    # The region-period cells that have data, numbered 0, 1, 2, ... in the order of region and
    # period: the number of a cell is its row in every table and array of first-stage results.
    #   regions, periods              the regions (strings) and periods (dates), sorted
    #   region_row, period_column     the position of each region and period in those lists
    #   region, period                for every cell, the positions of its region and period
    #   n                             for every cell, its number of observations
    #   position                      (regions x periods) the number of each cell, -1 without data
    #   region_order, period_order    the positions of the regions and periods in the order in
    #                                 which they first appear in the data

    def __init__(self, regions, periods, region, period, n, region_order, period_order):
        self.regions, self.periods = regions, periods
        self.region_row = {r: i for i, r in enumerate(regions)}
        self.period_column = {t: i for i, t in enumerate(periods)}
        self.region, self.period, self.n = region, period, n
        self.region_order, self.period_order = region_order, period_order
        self.position = np.full((len(regions), len(periods)), -1)
        self.position[region, period] = np.arange(len(n))

    def __len__(self):
        return len(self.n)

    def row(self, region, date):

        # The number of the cell of a region and a date, -1 if it has no data
        j, t = self.region_row.get(region, -1), self.period_column.get(date, -1)
        return -1 if j < 0 or t < 0 else int(self.position[j, t])

    def rows(self, regions, dates):

        # The numbers of the cells of the pairs (regions[i], dates[i]), -1 without data
        if len(regions) == 0:
            return np.zeros(0, dtype=int)
        j = pd.Series(regions, dtype=object).map(self.region_row).fillna(-1).to_numpy(dtype=int)
        t = pd.Series(dates, dtype=object).map(self.period_column).fillna(-1).to_numpy(dtype=int)
        return np.where((j < 0) | (t < 0), -1, self.position[j, t])


@dataclass
class Observations:

    # The cleaned data as the first stage uses them, sorted by cell: the number of the cell of
    # every observation, its outcome and its covariates (one column per name in `covariates`)
    cells: Cells
    cell: np.ndarray
    outcome: np.ndarray
    X: np.ndarray
    covariates: list

    def without(self, region):

        # The observations of all other regions
        cells = self.cells
        dropped = cells.region_row[region]
        keep = cells.region != dropped
        keep_rows = keep[self.cell]
        new_number = np.cumsum(keep) - 1

        # (a period that is only observed in the dropped region disappears)
        periods_left = np.unique(cells.period[keep])
        new_period = np.full(len(cells.periods), -1)
        new_period[periods_left] = np.arange(len(periods_left))
        region_left = cells.region[keep]
        left = Cells([r for r in cells.regions if r != region], [cells.periods[t] for t in periods_left],
                     region_left - (region_left > dropped), new_period[cells.period[keep]], cells.n[keep],
                     [j - (j > dropped) for j in cells.region_order if j != dropped],
                     [new_period[t] for t in cells.period_order if new_period[t] >= 0])
        return Observations(left, new_number[self.cell[keep_rows]], self.outcome[keep_rows], self.X[keep_rows], self.covariates)


def build_observations(data_copy, covariates_to_include):

    # Arrange the cleaned data (its region, matched period, outcome and covariate columns)
    region_codes, regions = pd.factorize(data_copy["region_71X9yTx"], sort=False)
    period_codes, periods = pd.factorize(data_copy["time_71X9yTx"], sort=False)
    regions, periods = regions.tolist(), to_dates(periods)

    # Number the regions and the periods in sorted order; the codes above are in order of appearance
    region_order, period_order = np.empty(len(regions), dtype=int), np.empty(len(periods), dtype=int)
    region_order[sorted(range(len(regions)), key=regions.__getitem__)] = np.arange(len(regions))
    period_order[sorted(range(len(periods)), key=periods.__getitem__)] = np.arange(len(periods))
    code = region_order[region_codes] * len(periods) + period_order[period_codes]

    order = np.argsort(code, kind="stable")
    present, cell, n = np.unique(code[order], return_inverse=True, return_counts=True)
    cells = Cells(sorted(regions), sorted(periods), present // len(periods), present % len(periods), n,
                  region_order.tolist(), period_order.tolist())
    X = np.empty((len(order), len(covariates_to_include)), order="F")
    for j, cov in enumerate(covariates_to_include):
        X[:, j] = data_copy[cov].to_numpy(dtype=float)[order]
    return Observations(cells, cell, data_copy["outcome_71X9yTx"].to_numpy(dtype=float)[order], X,
                        [str(cov) for cov in covariates_to_include])


def group_sums(values, group, n_groups):

    # Sums of a column, or of every column of a matrix, within groups numbered from 0
    if values.ndim == 1:
        return np.bincount(group, weights=values, minlength=n_groups)
    sums = np.empty((n_groups, values.shape[1]))
    for j in range(values.shape[1]):
        sums[:, j] = np.bincount(group, weights=values[:, j], minlength=n_groups)
    return sums


###########################################################################################
# Section 3: First-stage results beyond the lambdas (CovariateFit)                        #
###########################################################################################

class LambdaShift(NamedTuple):
    shift: np.ndarray       # the change in every cell's lambda
    covariates: list        # the covariates involved


@dataclass
class CovariateFit:

    # First-stage estimates other than the cell intercepts lambda, with one row (or entry) per
    # cell. `slopes` holds the covariate slopes gamma_{r,t} implied by the ccc, in the order of
    # `covariates` (0 for a covariate dropped in that cell), and `xbar` the cell's covariate
    # means; the integrated long differences need both (Karim & Webb 2026, eqs. 46-47). For the
    # cells of an edge case under ccc = "int", `cell_vcov` holds the HC covariance of (lambda,
    # gamma) from the cell's regression, which edge_case_se_integrated needs.
    # The last fields describe what the data leave undetermined. Under ccc = "int",
    # `null_space` holds, for every cell whose regression drops covariates, the directions in
    # which that cell's slopes can move without changing its fit (one column per dropped
    # covariate; see null_space_basis), and `covariate_scale` the root mean square of every
    # covariate over the data, the unit in which differences between covariate means are judged
    # (see dropped_covariate_effects). Under ccc = "add", `lambda_shifts` holds, for every
    # direction in which the additive slopes are undetermined and the lambdas change, the change
    # in every cell's lambda and the covariates involved, and `additive_rank` the rank of the
    # first-stage design and the rank expected (see additive_lambda_shifts); both are empty
    # when the lambdas are uniquely determined.
    covariates: list
    cells: Cells
    slopes: np.ndarray
    xbar: np.ndarray
    covariate_scale: np.ndarray
    cell_vcov: dict = field(default_factory=dict)
    null_space: dict = field(default_factory=dict)
    lambda_shifts: list = field(default_factory=list)
    additive_rank: list = field(default_factory=list)


# Relative tolerance of the checks of what the data leave undetermined (dropped_covariate_effects
# under ccc = "int", additive_lambda_shifts and additive_att_shifts under ccc = "add"):
# a change smaller than this share of the size of the quantities involved counts as zero
IDENTIFICATION_RTOL = 1e-8


###########################################################################################
# Section 4: The first stage: lambda_{r,t} for every region and period                    #
###########################################################################################

def first_stage(data_working, ccc, hc="hc1", edgecase=False, time_to_index=None, treatment_times=None,
                match_to_these_dates=None, treated_regions=None, use_pre_controls=None, common_adoption=False, warn=True):

    # Estimate lambda_{r,t} for every cell under the chosen ccc (Karim & Webb 2026, eq. 45).
    # `data_working` holds the cleaned data (Observations). Returns
    #   lambda_df    one row per cell: region, time, lambda, lambda_index, ccc
    #   vcov_lambda  the covariance matrix of the lambdas, indexed by lambda_index. It is only
    #                computed with `edgecase`, for the cells that an edge-case standard error
    #                needs (zero elsewhere); otherwise it is None
    #   fit          the covariate slopes and covariate means of every cell (a CovariateFit)
    # The lambdas are not estimated from the one large regression. The slopes are estimated from
    # outcomes and covariates demeaned within cells (the Frisch-Waugh-Lovell theorem) and
    # lambda_{r,t} = ybar_{r,t} - gamma' xbar_{r,t}. This gives the lambdas of the large regression.
    # `warn = False` silences the warnings about collinear covariates (used when the first
    # stage is re-estimated for the jackknife, after the full sample has been reported on).
    cells, X, p = data_working.cells, data_working.X, len(data_working.covariates)

    # Means of the outcome and of the covariates in every cell
    ybar = group_sums(data_working.outcome, data_working.cell, len(cells)) / cells.n
    xbar = group_sums(X, data_working.cell, len(cells)) / cells.n[:, None]
    fit = CovariateFit(data_working.covariates, cells, np.zeros((len(cells), p)), xbar, np.zeros(p))

    # With covariates: the outcome and the covariates demeaned within cells, the covariates
    # that each slope block keeps, and the slopes. The kept covariates are determined once, here,
    # and used by the regular and the edge-case procedure alike, so that both estimate the
    # same model. Without covariates (or under ccc = "none", which didint_plot uses) lambda is
    # the cell mean of the outcome.
    kept = None
    if ccc != "none" and p > 0:
        demeaned_outcome, demeaned = demean_within_cells(data_working, ybar, xbar)
        fit.covariate_scale = np.sqrt(np.mean(X**2, axis=0))
        if ccc == "add":
            additive = estimate_additive_slopes(cells, data_working.cell, demeaned_outcome, demeaned, null_space=warn)
            fit.slopes = additive.gamma_regions[cells.region] + additive.gamma_times[cells.period]
            # What the data leave undetermined beyond the split of the slopes between regions and periods
            if warn:
                additive_lambda_shifts(fit, additive)
        else:
            block = slope_block(cells, ccc)
            kept, basis = kept_covariates(demeaned, block[data_working.cell], cells, ccc, fit, warn=warn)
            fit.slopes = estimate_slopes(basis, demeaned_outcome, block[data_working.cell])[block]
    lambdas = ybar - np.sum(fit.slopes * xbar, axis=1)

    # With `edgecase`, the cells behind an ATT(r,t) with a single control (if there are any) also
    # get the covariances of their lambdas, from first_stage_edgecase. Under common adoption the
    # edge case is another one (see find_edgecase_cells_common).
    vcov_lambda = None
    if edgecase:
        if common_adoption:
            edgecase_cells = find_edgecase_cells_common(cells, treated_regions)
        else:
            edgecase_cells = find_edgecase_cells(cells, treated_regions, treatment_times, time_to_index,
                                                 match_to_these_dates, use_pre_controls)
        if len(edgecase_cells) > 0:
            vcov_lambda = first_stage_edgecase(data_working, ccc, edgecase_cells, hc, fit, kept)

    lambda_df = pd.DataFrame({"region": np.array(cells.regions, dtype=object)[cells.region],
                              "time": np.array(cells.periods, dtype=object)[cells.period],
                              "lambda": lambdas, "lambda_index": np.arange(len(cells)), "ccc": ccc})
    return lambda_df, vcov_lambda, fit


def demean_within_cells(data, ybar, xbar):

    # The outcome and every covariate, demeaned within cells.
    # A covariate that does not vary within a cell (for example one measured at the region-period
    # level) is absorbed by the cell dummies. Its demeaned values are set to exactly zero:
    # subtracting the mean of identical values can leave rounding noise of about 1e-17, and a
    # regression on a column of pure rounding noise returns an arbitrary slope.
    first_of_cell = np.concatenate([[0], np.cumsum(data.cells.n)[:-1]])
    demeaned = np.empty_like(data.X)
    for j in range(data.X.shape[1]):
        x = data.X[:, j]
        constant = np.minimum.reduceat(x, first_of_cell) == np.maximum.reduceat(x, first_of_cell)
        demeaned[:, j] = x - xbar[data.cell, j]
        demeaned[constant[data.cell], j] = 0.0
    return data.outcome - ybar[data.cell], demeaned


def slope_block(cells, ccc):

    # The slope block of every cell: the observations that share one set of covariate slopes are
    # all the data ("hom"), a region ("region"), a period ("time") or a cell ("int")
    if ccc == "hom":
        return np.zeros(len(cells), dtype=int)
    return {"region": cells.region, "time": cells.period, "int": np.arange(len(cells))}[ccc]


# Relative tolerance of the collinearity rule in prune_covariate_columns: a covariate is
# dropped when less than this share of it (in norm) is left after removing what the
# covariates before it explain. 1e-7 is also the tolerance of R's lm().
COLLINEARITY_RTOL = 1e-7

# Relative tolerance for a cell that an edge-case regression fits exactly (first_stage_edgecase):
# residuals below this share of the largest term of the fit are rounding error
EXACT_FIT_RTOL = 1e-11


def kept_covariates(demeaned, block, cells, ccc, fit, warn=True):

    # The covariates that each slope block keeps under ccc = "hom", "region", "time" and "int",
    # as a (blocks x covariates) matrix of flags. `demeaned` holds the covariates demeaned
    # within cells (see demean_within_cells) and `block` the slope block of every observation.
    # When the demeaned covariates of a block are linearly dependent, its slopes, and with them
    # the lambdas, are not determined by the data. The ATTs would only be unaffected if the
    # lambdas could change by amounts that are additive in region and period, which cancel in
    # the long differences; collinear covariates do not have that form in general. Redundant
    # covariates are therefore dropped, by the rule of prune_covariate_columns, and have slope
    # 0 in that block.
    # Under "hom", "region" and "time" a warning names every covariate that was dropped although
    # it varies within cells.
    # Under "int" the block is a cell and demeaning within the cell is centering at the cell
    # means, as needed for a regression with an intercept: covariates can be collinear with the
    # intercept without being collinear with each other (the dummies of a factor whose
    # reference category does not occur in the cell add up to one). No warning is given here:
    # whether a dropped covariate affects an ATT(r,t) depends on where the cell's slopes are
    # evaluated, which is checked once the ATT(r,t)'s are known (warn_dropped_covariates_int).
    # For that check fit.null_space gets, for every cell that drops covariates, a basis of the
    # directions in which its slopes are undetermined (see null_space_basis).
    # ccc = "add" keeps every covariate (see estimate_additive_slopes).
    # Also returns the orthogonal basis of every block, from which its slopes are estimated.
    basis = prune_covariate_columns(demeaned, block)
    if ccc == "int":
        for cell in np.flatnonzero(~basis.kept.all(axis=1)):
            fit.null_space[int(cell)] = null_space_basis(basis.R[cell], basis.kept[cell])
    elif warn:
        warn_collinear_covariates(fit.covariates, basis.collinear, cells, ccc)
    return basis.kept, basis


class OrthogonalBasis(NamedTuple):

    # The Gram-Schmidt orthogonalization of the covariates of every slope block
    kept: np.ndarray         # (blocks x covariates) the covariate is kept in the block
    collinear: np.ndarray    # (blocks x covariates) the covariate was dropped as collinear
    Q: np.ndarray            # (observations x covariates) the orthonormal columns, 0 where not kept
    R: np.ndarray            # (blocks x covariates x covariates) the coefficients: X = Q R


def prune_covariate_columns(X, block=None):

    # Which columns of X (the covariates, demeaned within cells) to keep in every slope block,
    # going through them in order, which is the order in which the user listed the covariates
    # (with the dummies of a factor in its place). A column is kept if it is not, up to the
    # relative tolerance COLLINEARITY_RTOL, a linear combination of the columns kept before it:
    # the norm of what is left of it after projecting on those columns must exceed the
    # tolerance times its own norm. This is a Gram-Schmidt orthogonalization without column
    # pivoting, so the decision does not depend on the units of the covariates, only on their
    # order. (Each column is orthogonalized twice, which keeps the result accurate to rounding
    # error when columns are nearly dependent.) All blocks are handled at once: `block` gives the
    # block of every row (by default there is a single one).
    # A column of zeros (a covariate without any within-cell variation in the block, which the
    # cell dummies absorb) is neither kept nor collinear.
    n, p = X.shape
    block = np.zeros(n, dtype=int) if block is None else block
    n_blocks = int(block.max()) + 1 if n > 0 else 1
    kept, collinear = np.zeros((n_blocks, p), dtype=bool), np.zeros((n_blocks, p), dtype=bool)
    Q, R = np.zeros((n, p), order="F"), np.zeros((n_blocks, p, p))
    for j in range(p):
        column = X[:, j].copy()
        column_norm = np.sqrt(group_sums(column**2, block, n_blocks))
        for _ in range(2):
            for i in range(j):
                coefficient = group_sums(Q[:, i] * column, block, n_blocks)
                column -= coefficient[block] * Q[:, i]
                R[:, i, j] += coefficient
        remainder = np.sqrt(group_sums(column**2, block, n_blocks))
        kept[:, j] = remainder > COLLINEARITY_RTOL * column_norm
        collinear[:, j] = ~kept[:, j] & (column_norm > 0)
        R[kept[:, j], j, j] = remainder[kept[:, j]]
        Q[:, j] = column * np.divide(1.0, remainder, out=np.zeros(n_blocks), where=kept[:, j])[block]
    return OrthogonalBasis(kept, collinear, Q, R)


def estimate_slopes(basis, y, block):

    # The slopes of every slope block (blocks x covariates), from the regression of the demeaned
    # outcome y on the block's kept covariates, demeaned; there is no intercept, as both sides
    # are demeaned. The kept covariates are linearly independent, so the least-squares
    # solution is unique: it solves R gamma = Q'y. A covariate that is not kept has slope 0.
    n_blocks, p = basis.kept.shape
    right_side, remainder = np.zeros((n_blocks, p)), y.copy()
    for _ in range(2):
        for i in range(p):
            coefficient = group_sums(basis.Q[:, i] * remainder, block, n_blocks)
            remainder -= coefficient[block] * basis.Q[:, i]
            right_side[:, i] += coefficient
    # (rows and columns of covariates that are not kept are replaced by those of the identity)
    both_kept = basis.kept[:, :, None] & basis.kept[:, None, :]
    system = np.where(both_kept, basis.R, np.eye(p))
    return np.linalg.solve(system, right_side[:, :, None])[:, :, 0]


def null_space_basis(R, kept):

    # A basis of the null space of the covariates X of one cell, centered at the cell means,
    # consistent with the columns that prune_covariate_columns keeps: one basis vector per
    # dropped column j, as the columns of the matrix returned. R holds the coefficients of the
    # orthogonalization, X = Q R. If column j is zero (the covariate does not vary in the cell),
    # the vector is the unit vector e_j. Otherwise column j is a linear combination of the kept
    # columns before it, x_j = sum_i c_i x_i, and the vector is e_j - sum_i c_i e_i. Adding any
    # multiple of a basis vector to the cell's slopes leaves its fitted values on its own data
    # unchanged.
    p = len(kept)
    dropped = np.flatnonzero(~kept)
    basis = np.zeros((p, len(dropped)))
    for column, j in enumerate(dropped):
        basis[j, column] = 1.0
        kept_before = np.flatnonzero(kept[:j])
        if len(kept_before) > 0 and np.any(R[kept_before, j] != 0):
            basis[kept_before, column] = -np.linalg.solve(R[np.ix_(kept_before, kept_before)], R[kept_before, j])
    return basis


def warn_collinear_covariates(covariates, collinear, cells, ccc):

    # One warning that names every covariate dropped as collinear and where it was dropped
    # (ccc = "hom", "region" and "time")
    if not collinear.any():
        return
    if ccc == "hom":
        blocks, labels = [0], [""]
    elif ccc == "region":
        blocks, labels = cells.region_order, [f"region {r}" for r in cells.regions]
    else:
        blocks, labels = cells.period_order, [f"period {t}" for t in cells.periods]
    descriptions = []
    for j, cov in enumerate(covariates):
        where = [labels[block] for block in blocks if collinear[block, j]]
        if not where:
            continue
        more = f" and {len(where) - 3} more" if len(where) > 3 else ""
        descriptions.append(cov if ccc == "hom" else f"{cov} ({join(where[:3])}{more})")
    warn(f"Under ccc = \"{ccc}\", collinear covariates were dropped"
         + ("" if ccc == "hom" else " where their slopes are estimated") + f": {join(descriptions, '; ')}"
         ". Which of the collinear covariates is dropped depends on the order in which they are entered in "
         "'covariates', and the estimates can depend on that choice.")


class AdditiveSlopes(NamedTuple):
    gamma_regions: np.ndarray    # the slopes, one row per region
    gamma_times: np.ndarray      # and one row per period
    null_space: np.ndarray       # the directions in which the solution can move without changing the
                                 # fit, one per column: the regions' slopes, then the periods'
    rank: int                    # the rank of the design
    expected_rank: int           # the rank that the split between regions and periods alone would leave


def estimate_additive_slopes(cells, cell, y, X, null_space=True):

    # ccc = "add": region slopes gamma_r and period slopes gamma_t are estimated jointly, from the
    # regression of the demeaned outcome y on a design with one block of covariate columns
    # per region followed by one per period. An observation of region r in period t has its
    # demeaned covariates (its row of X) in the block of r and in the block of t.
    # This design is always rank deficient: adding a constant to every region's slope of a
    # covariate and subtracting it from every period's slope leaves the slope of every cell,
    # gamma_r + gamma_t, unchanged. Every least-squares solution therefore gives the same
    # lambdas, and no covariate is dropped. The solution returned is a basic one: the
    # coefficients of the columns that are found linearly dependent on others are zero.
    # The columns are scaled to unit length, and a column counts as linearly dependent on the
    # others when less than COLLINEARITY_RTOL of it is left once they are removed: the same
    # scale-free rule as in prune_covariate_columns. (A column of zeros, a covariate without
    # within-cell variation in that region or period, keeps scale 1.) Scaling the columns
    # changes neither the fitted values nor the lambdas; the slopes and the null space are
    # scaled back.
    # The design itself is never formed. The rows of a cell are first replaced by the triangular
    # factor of their QR decomposition, which has the same least-squares solutions. The region
    # columns are then eliminated, region by region (those of different regions have no rows in
    # common), which leaves a least-squares problem in the period slopes alone.
    # The null space (only computed with `null_space = True`) has one vector per dependent column:
    # a one in that column and minus its coefficients on the columns it depends on.
    p, R, T = X.shape[1], len(cells.regions), len(cells.periods)
    region_scale = np.sqrt(group_sums(X**2, cells.region[cell], R))
    period_scale = np.sqrt(group_sums(X**2, cells.period[cell], T))
    region_scale = np.divide(1.0, region_scale, out=np.ones((R, p)), where=region_scale > 0)
    period_scale = np.divide(1.0, period_scale, out=np.ones((T, p)), where=period_scale > 0)

    # Eliminate the region columns. For region r, with its rows [A | B | y] (A its own columns, B
    # the period columns): the independent columns of A give A = Q_r R_r, and the rows left for
    # the periods are [B | y] - Q_r Q_r' [B | y]. They are collected in `rows`, which is replaced
    # by its own triangular factor whenever it gets long.
    boundaries = np.concatenate([[0], np.cumsum(cells.n)])
    cells_of_region = np.concatenate([[0], np.cumsum(np.bincount(cells.region, minlength=R))])
    region_kept, region_R = np.zeros((R, p), dtype=bool), np.zeros((R, p, p))
    region_QB = np.zeros((R, p, T * p + 1))
    rows, n_rows = [], 0
    for r in range(R):
        own_cells = range(cells_of_region[r], cells_of_region[r + 1])
        A, By = np.zeros((len(own_cells) * p, p)), np.zeros((len(own_cells) * p, T * p + 1))
        for i, k in enumerate(own_cells):
            in_cell = slice(boundaries[k], boundaries[k + 1])
            factor = np.linalg.qr(np.column_stack([X[in_cell], y[in_cell]]), mode="r")[:p]
            t, block = cells.period[k], slice(i * p, i * p + len(factor))
            A[block] = factor[:, :p] * region_scale[r]
            By[block, t * p:(t + 1) * p] = factor[:, :p] * period_scale[t]
            By[block, -1] = factor[:, p]
        basis = prune_covariate_columns(A)
        region_kept[r], region_R[r] = basis.kept[0], basis.R[0]
        for _ in range(2):
            coefficients = basis.Q.T @ By
            By -= basis.Q @ coefficients
            region_QB[r] += coefficients
        rows.append(By)
        n_rows += len(By)
        if n_rows > 4 * (T * p + 1) + 2000:
            rows = [np.linalg.qr(np.concatenate(rows), mode="r")]
            n_rows = len(rows[0])
    rows = np.concatenate(rows)

    # The period slopes, with the same rule for dependent columns (their length was 1 before the
    # region columns were removed)
    period_kept, Q = np.zeros(T * p, dtype=bool), np.zeros((len(rows), T * p), order="F")
    period_R, right_side = np.zeros((T * p, T * p)), np.zeros(T * p)
    for j in range(T * p):
        column = rows[:, j].copy()
        for _ in range(2):
            coefficients = Q[:, :j].T @ column
            column -= Q[:, :j] @ coefficients
            period_R[:j, j] += coefficients
        remainder = np.linalg.norm(column)
        if remainder > COLLINEARITY_RTOL:
            period_kept[j], period_R[j, j], Q[:, j] = True, remainder, column / remainder
    remainder = rows[:, -1].copy()
    for _ in range(2):
        coefficients = Q.T @ remainder
        remainder -= Q @ coefficients
        right_side += coefficients

    # Coefficients of the independent period columns, and then of the independent region columns
    independent = np.flatnonzero(period_kept)
    period_R_kept = period_R[np.ix_(independent, independent)]
    both_kept = region_kept[:, :, None] & region_kept[:, None, :]
    region_R_kept = np.where(both_kept, region_R, np.eye(p))

    def region_part(period_part, last_column):
        # -R_r^-1 Q_r' (B period_part - last_column y) for every region
        coefficients = region_QB[:, :, :-1] @ period_part - last_column * region_QB[:, :, -1:]
        return -np.linalg.solve(region_R_kept, np.where(region_kept[:, :, None], coefficients, 0.0))

    solution = np.zeros((T * p, 1))
    solution[independent, 0] = np.linalg.solve(period_R_kept, right_side[independent])
    gamma_times = solution.reshape(T, p) * period_scale
    gamma_regions = region_part(solution, 1.0)[:, :, 0] * region_scale

    rank = int(region_kept.sum() + period_kept.sum())
    if not null_space:
        return AdditiveSlopes(gamma_regions, gamma_times, np.zeros(((R + T) * p, 0)), rank, 0)

    # The null space: first the vectors of the dependent region columns, then those of the periods
    region_vectors = []
    for r, j in zip(*np.nonzero(~region_kept)):
        vector = np.zeros((R + T, p))
        vector[r] = -np.linalg.solve(region_R_kept[r], np.where(region_kept[r], region_R[r, :, j], 0.0))
        vector[r, j] = 1.0
        region_vectors.append(vector.ravel())
    dependent = np.flatnonzero(~period_kept)
    period_part = np.zeros((T * p, len(dependent)))
    period_part[independent] = -np.linalg.solve(period_R_kept, period_R[np.ix_(independent, dependent)])
    period_part[dependent, np.arange(len(dependent))] = 1.0
    period_vectors = np.concatenate([region_part(period_part, 0.0).reshape(R * p, len(dependent)), period_part])
    directions = np.column_stack([*region_vectors, period_vectors]) * np.concatenate([region_scale, period_scale]).reshape(-1, 1)

    # The split between regions and periods costs one rank per covariate and per connected
    # component of the graph that links each region to the periods it is observed in (one
    # component, unless the panel falls apart into groups of regions observed in disjoint sets
    # of periods)
    expected_rank = p * (R + T - count_panel_components(cells))
    return AdditiveSlopes(gamma_regions, gamma_times, directions, rank, expected_rank)


def additive_lambda_shifts(fit, additive):

    # ccc = "add": find the directions in which the least-squares solution is undetermined and
    # that change the lambdas, and record them in `fit`.
    # Moving the solution along a null-space direction d changes the slopes of cell (r,t) by
    # d_r + d_t and its lambda by -(d_r + d_t)' xbar_{r,t}. For the split between regions and
    # periods d_r + d_t = 0 in every cell, so the lambdas do not change: that direction is
    # harmless and is skipped. Any other direction changes some lambdas; whether it changes
    # an ATT is checked once the ATT(r,t)'s are known (warn_additive_identification).
    # A lambda counts as changed when the change exceeds IDENTIFICATION_RTOL times
    # sum_i w_i scale_i, with w_i the largest entry of d for covariate i and scale_i the root
    # mean square of covariate i over the data. The covariates recorded as involved are those
    # whose own term of the change, (d_r + d_t)_i xbar_i, exceeds the same threshold in some cell.
    cells, R = fit.cells, len(fit.cells.regions)
    for direction in additive.null_space.T:
        d = direction.reshape(-1, len(fit.covariates))
        weight = np.max(np.abs(d), axis=0)

        # Each covariate's term of the change in every cell's lambda, and the changes themselves
        terms = (d[cells.region] + d[R + cells.period]) * fit.xbar
        shifts = -np.sum(terms, axis=1)
        threshold = IDENTIFICATION_RTOL * np.dot(weight, fit.covariate_scale)
        if np.max(np.abs(shifts)) > threshold:
            involved = [cov for cov, term in zip(fit.covariates, np.max(np.abs(terms), axis=0)) if term > threshold]
            fit.lambda_shifts.append(LambdaShift(shifts, involved))
    if fit.lambda_shifts:
        fit.additive_rank += [additive.rank, additive.expected_rank]


def count_panel_components(cells):

    # Number of connected components of the graph whose nodes are the regions and the periods,
    # with a link between a region and every period it is observed in
    R, T = len(cells.regions), len(cells.periods)
    links = coo_array((np.ones(len(cells)), (cells.region, R + cells.period)), shape=(R + T, R + T))
    return connected_components(links, directed=False)[0]


###########################################################################################
# Section 5: The first stage with covariances, for edge-case standard errors              #
#                                                                                         #
# An ATT(r,t) with a single control c is a combination of the lambdas of four cells,      #
# (r, g1), (r, t), (c, g1) and (c, t), and its edge-case standard error needs their       #
# covariances. Those come from regressions of the outcome on cell dummies and the         #
# covariates, in blocks that follow the ccc: one regression per cell ("int"), per region  #
# ("region"), per period ("time") or a single one ("hom").                                #
###########################################################################################

def find_edgecase_cells(cells, treated_regions, treatment_times, time_to_index, match_to_these_dates, use_pre_controls):

    # The cells behind every ATT(r,t) that has exactly one valid control, whatever the agg: for
    # treated region r, period t and control c, the cells (r, g1), (r, t), (c, g1) and (c, t).
    # Empty if there is no such ATT(r,t).
    treated_time_map = dict(zip(treated_regions, treatment_times))
    found = set()
    for trt_region, g in treated_time_map.items():
        g1 = match_to_these_dates[time_to_index[g] - 1]
        for t in match_to_these_dates[time_to_index[g]:]:
            if cells.row(trt_region, t) < 0 or cells.row(trt_region, g1) < 0:
                continue

            # Valid controls: never-treated regions and, with use_pre_controls, regions not yet
            # treated at t, observed in both t and g1
            valid_controls = [cs for cs in cells.regions
                              if (cs not in treated_time_map or (use_pre_controls and t < treated_time_map[cs]))
                              and cells.row(cs, t) >= 0 and cells.row(cs, g1) >= 0]
            if len(valid_controls) == 1:
                found |= {cells.row(region, time) for region in (trt_region, valid_controls[0]) for time in (g1, t)}
    return np.array(sorted(found), dtype=int)


def find_edgecase_cells_common(cells, treated_regions):

    # Under common adoption the ATT comes from one regression on region and period effects,
    # which has residuals to build a standard error from unless it has as many coefficients
    # as cells: one treated region, one control region, one period before treatment and one
    # after (see two_by_two_se). With policies there is one regression per policy, each on the
    # policy's treated regions and the controls. So the edge case can only arise when the data
    # have two periods and a single control region; every cell is then returned. Otherwise
    # there are none.
    two_periods = len(cells.periods) == 2
    one_control = len(set(cells.regions) - set(treated_regions)) == 1
    return np.arange(len(cells)) if two_periods and one_control else np.zeros(0, dtype=int)


def first_stage_edgecase(data_working, ccc, edgecase_cells, hc, fit, kept):

    # The HC covariance matrix of the lambdas of the cells `edgecase_cells`, and of every cell
    # that shares slopes with one of them (all cells under "hom", the cells of the same region
    # under "region", of the same period under "time"), from regressions of the outcome on cell
    # dummies and the covariates. Cells in different blocks are estimated separately, so their
    # covariances are zero.
    # The blocks are the slope blocks of the ccc, and each regression includes the covariates
    # that its block keeps (`kept`, see kept_covariates): the same covariates as the regular
    # procedure, so both give the same lambdas (the Frisch-Waugh-Lovell theorem).
    cells, n_covariates = data_working.cells, len(fit.covariates)
    vcov_lambda = np.zeros((len(cells), len(cells)))
    block_of_cell = slope_block(cells, ccc)
    for block in np.unique(block_of_cell[edgecase_cells]):
        cells_seen = np.flatnonzero(block_of_cell == block)
        rows = np.flatnonzero(np.isin(data_working.cell, cells_seen))

        # Cell dummies, and the covariates that the block keeps. The others either do not vary
        # within any cell of the block (the cell dummies absorb them) or are collinear with
        # covariates listed before them.
        D_block = (data_working.cell[rows, None] == cells_seen).astype(float)
        kept_positions = np.flatnonzero(kept[block]) if kept is not None else np.zeros(0, dtype=int)
        Z = np.column_stack([D_block, data_working.X[np.ix_(rows, kept_positions)]])
        y = data_working.outcome[rows]
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]

        # A cell that the regression fits exactly (such as one with a single observation, or
        # one where a covariate explains the outcome completely) has residuals of zero.
        # Rounding leaves about 1e-16 of the size of the terms of the fit, which edge_case_se
        # would take for a variance, so such residuals are set to exactly zero.
        resid = y - Z @ beta
        term_size = max(np.abs(y).max(), np.abs(Z * beta).max())
        local_cell = np.searchsorted(cells_seen, data_working.cell[rows])
        largest = np.zeros(len(cells_seen))
        np.maximum.at(largest, local_cell, np.abs(resid))
        resid[(largest <= EXACT_FIT_RTOL * term_size)[local_cell]] = 0.0

        # Without residual degrees of freedom the covariance matrix (and so the edge-case SE)
        # cannot be computed. The design has full column rank, as the kept covariates are
        # linearly independent after removing the cell dummies; the rank is still checked, as
        # a guard against inverting a singular matrix.
        n, k = Z.shape
        singular_values = np.linalg.svd(Z, compute_uv=False)
        estimable = n > k and singular_values[-1] > k * np.finfo(float).eps * singular_values[0]
        V = compute_hc_covariance(Z, resid, hc) if estimable else np.full((k, k), np.nan)
        n_cells = len(cells_seen)
        vcov_lambda[np.ix_(cells_seen, cells_seen)] = V[:n_cells, :n_cells]

        # Under "int" with covariates the block is one cell. Keep the HC covariance of its
        # (lambda, gamma), with zero rows and columns for dropped covariates:
        # edge_case_se_integrated needs it.
        if ccc == "int" and n_covariates > 0:
            positions = np.concatenate([[0], 1 + kept_positions])
            cell_vcov = np.zeros((1 + n_covariates, 1 + n_covariates))
            cell_vcov[np.ix_(positions, positions)] = V
            fit.cell_vcov[int(cells_seen[0])] = cell_vcov if estimable else np.full_like(cell_vcov, np.nan)
    return vcov_lambda
