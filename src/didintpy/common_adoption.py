###########################################################################################
# common_adoption.py: the second stage under common adoption                              #
#                                                                                         #
#   Section 1: The region-period cells                                                    #
#   Section 2: The regression on region effects, period effects and the treatment         #
#   Section 3: Second-stage outcomes and the ATT of an assignment                         #
#   Section 4: The estimates and their HC standard errors                                 #
#   Section 5: Jackknife                                                                  #
#   Section 6: Randomization inference                                                    #
#   Section 7: Warnings about what the first stage leaves undetermined                    #
#   Section 8: The whole second stage, as didint() calls it                               #
#                                                                                         #
# When every treated region is first treated in the same period g, the ATT is the         #
# coefficient beta of one regression of the first-stage estimates on region effects,      #
# period effects and the treatment indicator D_{j,t} = 1(j is treated, t >= g):           #
#   v_{j,t} = alpha_j + theta_t + beta D_{j,t} + u_{j,t}                                  #
# (Karim, Webb, Austin & Strumpf 2026, Section 5.1, eq. 42), weighted by the cells'       #
# numbers of observations (their eq. 41) unless weighting = "none". The outcome v_{j,t}   #
# is lambda_{j,t} for every ccc except "int" with covariates, where it is the cell's      #
# fitted outcome at covariate means of the treated regions (see second_stage_outcomes).   #
# The first stage is the same as under staggered adoption.                                #
#                                                                                         #
# Papers referred to in the comments:                                                     #
#   Karim, Webb, Austin & Strumpf (2026), "Difference-in-Differences with Unpoolable      #
#       Data" (the UN-DID paper)                                                          #
#   Karim & Webb (2026), "Good Controls Gone Bad: Difference-in-Differences with          #
#       Covariates" (the DID-INT paper)                                                   #
###########################################################################################

import random
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.linalg.lapack import dgetrf, dgetrs

from . import batched_engine as engine
from . import estimate_didint as estimator
from ._messages import DiDIntError, warn
from .common_computation import IDENTIFICATION_RTOL, first_stage, hc_omega, ismissing, missing

###########################################################################################
# Section 1: The region-period cells                                                      #
###########################################################################################

@dataclass
class CommonAdoptionCells:

    # First-stage estimates of every cell as (region x period) matrices: rows follow `regions`,
    # columns `periods` (the periods that have data, in order). Entries of cells without data
    # are zero and flagged in `observed`. `slopes` and `xbar` hold the covariate slopes
    # gamma_{j,t} and covariate means xbar_{j,t}; their third dimension is empty unless the
    # outcomes are integrated (ccc = "int" with covariates).
    regions: list
    periods: list
    post: np.ndarray            # the period is the treatment period or later
    observed: np.ndarray
    lambda_: np.ndarray
    n: np.ndarray               # observations n_{j,t}
    lambda_index: np.ndarray    # position of the lambda in the covariance matrix of the lambdas
    slopes: np.ndarray
    xbar: np.ndarray


def common_adoption_cells(lambda_df, first_stage_cells, treatment_time, integration=None):

    # Arrange the lambdas of lambda_df, the cells' numbers of observations and, with
    # `integration`, their slopes and covariate means into the matrices of CommonAdoptionCells
    index = first_stage_cells.position
    observed = index >= 0

    def matrix(values):
        # (a zero in the cells without data, whose index is -1)
        return np.where(observed, np.append(values, 0.0)[index], 0.0)

    p = 0 if integration is None else len(integration.covariates)
    slopes, xbar = np.zeros((*index.shape, p)), np.zeros((*index.shape, p))
    if p > 0:
        slopes[observed], xbar[observed] = integration.slopes[index[observed]], integration.xbar[index[observed]]
    return CommonAdoptionCells(first_stage_cells.regions, first_stage_cells.periods,
                               np.array([t >= treatment_time for t in first_stage_cells.periods]), observed,
                               matrix(lambda_df["lambda"].to_numpy()), matrix(first_stage_cells.n.astype(float)), index, slopes, xbar)


def second_stage_weights(cells, included, weighted):

    # Weight of every cell in the second-stage regression of the regions `included`: its
    # number of observations n_{j,t} (Karim, Webb, Austin & Strumpf 2026, eq. 41; the common
    # denominator of those weights does not affect the estimate), or 1 if not `weighted`.
    # Cells without data and cells of other regions have weight zero.
    return (cells.n if weighted else cells.observed.astype(float)) * included[:, None]


def treatment_indicator(cells, treated):

    # D_{j,t}: 1 in the cells of the `treated` regions from the treatment period on
    return np.outer(treated, cells.post).astype(float)


###########################################################################################
# Section 2: The regression on region effects, period effects and the treatment           #
#                                                                                         #
# The regression has one observation per cell and one dummy per region and per period,    #
# so it is never formed as a matrix. By the Frisch-Waugh-Lovell theorem                   #
#   beta = sum_{j,t} w_{j,t} Dres_{j,t} v_{j,t} / sum_{j,t} w_{j,t} Dres_{j,t} D_{j,t},   #
# where Dres is what is left of D after the weighted projection on the region and period  #
# effects. That projection solves the normal equations                                    #
#   a_j alpha_j + sum_t w_{j,t} theta_t = sum_t w_{j,t} y_{j,t}      (one per region)     #
#   sum_j w_{j,t} alpha_j + c_t theta_t = sum_j w_{j,t} y_{j,t}      (one per period)     #
# with a_j and c_t the sums of the weights of a region and of a period. Eliminating the   #
# alphas leaves a system in the thetas alone, H theta = b with                            #
# H = diag(c) - W' diag(1/a) W, of the size of the number of periods.                     #
###########################################################################################

class TwoWayProjection(NamedTuple):

    # The weighted projection on region and period effects for the cell weights W (regions x
    # periods, zero for cells that are not used). H is singular: within every group of regions
    # and periods that are linked through cells, the period effects are only determined up to a
    # constant. One period of every group has its effect set to zero (as does a period without
    # cells) and the system is solved for the others (`free`), which loses nothing: every
    # solution gives the same fitted values. `n_effects` is the number of independent region
    # and period effects: regions + periods - groups.
    W: np.ndarray
    inverse_region_weight: np.ndarray     # 1 / a_j, 0 for a region without cells
    free: np.ndarray
    H: tuple                              # LU factorization of H over the free periods
    n_effects: int


def two_way_projection(W):
    region_weight, period_weight = W.sum(axis=1), W.sum(axis=0)
    inverse_region_weight = np.divide(1.0, region_weight, out=np.zeros_like(region_weight), where=region_weight > 0)

    # Groups of linked periods: two periods are linked if a region has cells in both, and every
    # region with cells belongs to the group of its periods. Each period gets the number of the
    # first period of its group.
    used = (W > 0).astype(float)
    linked = (used.T @ used > 0) | np.eye(W.shape[1], dtype=bool)
    while True:
        further = linked.astype(float) @ linked > 0
        if (further == linked).all():
            break
        linked = further
    reference = np.argmax(linked, axis=1)

    # The first period of every group is its reference period; the others are free
    has_cells = period_weight > 0
    free = np.flatnonzero(has_cells & (reference != np.arange(len(reference))))
    n_groups = len(np.unique(reference[has_cells]))
    n_effects = int(np.count_nonzero(region_weight > 0) + np.count_nonzero(has_cells) - n_groups)

    H = np.diag(period_weight) - W.T @ (inverse_region_weight[:, None] * W)
    factorization = dgetrf(H[np.ix_(free, free)])[:2] if len(free) > 0 else ()
    return TwoWayProjection(W, inverse_region_weight, free, factorization, n_effects)


def fixed_effects_fit(projection, Y):

    # Fitted values alpha_j + theta_t of the weighted regression of Y (regions x periods) on
    # region and period effects. Y must be finite in every cell, used or not.
    W = projection.W
    WY = W * Y
    region_sums = WY.sum(axis=1)
    theta = np.zeros(W.shape[1])
    if len(projection.free) > 0:
        b = WY.sum(axis=0) - (projection.inverse_region_weight * region_sums) @ W
        theta[projection.free] = dgetrs(*projection.H, b[projection.free])[0]
    alpha = projection.inverse_region_weight * (region_sums - W @ theta)
    return alpha[:, None] + theta


# The treatment effect is identified when the region and period effects do not explain the
# treatment indicator: sum w Dres D must exceed this share of sum w D. Where the effects
# explain D exactly (no control region, no pre-treatment cell of the treated regions, ...) the
# ratio is rounding error, at most 1e-15 in the cases tried; where they do not, it was at
# least 1e-7 even when the cell weights differ by a factor of 1e6.
TREATMENT_IDENTIFICATION_RTOL = 1e-11


def treatment_residual(projection, D):

    # Dres, what is left of the treatment indicator after the projection on region and period
    # effects, and sum w Dres D = sum w Dres^2, the denominator of beta. The denominator is NaN
    # when the treatment effect is not identified.
    Dres = D - fixed_effects_fit(projection, D)
    WD = projection.W * D
    denominator = np.sum(WD * Dres)
    identified = denominator > TREATMENT_IDENTIFICATION_RTOL * np.sum(WD)
    return Dres, denominator if identified else np.nan


def second_stage_coefficient(projection, Y, D):

    # beta of the weighted regression of Y on region effects, period effects and D (Karim,
    # Webb, Austin & Strumpf 2026, eq. 42); NaN if it is not identified
    Dres, denominator = treatment_residual(projection, D)
    return np.sum(projection.W * Dres * Y) / denominator


def second_stage_regression(projection, Y, D, hc):

    # beta of the same regression with its HC standard error and its two-sided p-value from a
    # t distribution with n - k degrees of freedom: n cells and k = `n_effects` + 1
    # coefficients. The standard error and p-value are missing without residual degrees of
    # freedom, and all three when beta is not identified.
    # The variance is the element of the sandwich (X'X)^-1 X' Omega X (X'X)^-1 that belongs to
    # beta, with the rows of the regression scaled by the square roots of their weights. After
    # partialling out the region and period effects it is
    #   sum_i d_i^2 omega_i / (sum_i d_i^2)^2,   d_i = sqrt(w_i) Dres_i,
    # where omega_i is the squared scaled residual e_i^2 = w_i (Yres_i - beta Dres_i)^2 with the
    # adjustment of the chosen estimator (see hc_omega). HC2-HC4 use the leverages, which are
    # those of the region and period effects plus d_i^2 / sum d^2.
    W = projection.W
    Dres, denominator = treatment_residual(projection, D)
    if not np.isfinite(denominator):
        return estimator.FAILED_REGRESSION
    Yres = Y - fixed_effects_fit(projection, Y)
    beta = np.sum(W * Dres * Yres) / denominator
    if not np.isfinite(beta):
        return estimator.FAILED_REGRESSION

    used = W > 0
    n, k = int(np.count_nonzero(used)), projection.n_effects + 1
    if n <= k:
        return estimator.Estimate(beta, missing, missing)

    w = W[used]
    d2 = w * Dres[used] ** 2
    e2 = w * (Yres[used] - beta * Dres[used]) ** 2
    h = fixed_effects_leverage(projection)[used] + d2 / denominator if hc in ("hc2", "hc3", "hc4") else None
    omega = hc_omega(e2, h, n, k, hc)
    with np.errstate(all="ignore"):
        se = np.sqrt(np.sum(d2 * omega)) / denominator
        return estimator.Estimate(beta, se, estimator.two_sided_pvalue(beta / se, n - k))


def fixed_effects_leverage(projection):

    # Leverage of every cell in the weighted regression on region and period effects alone:
    # w_{j,t} z' (Z'WZ)^- z for the cell's row z of dummies. With G the inverse of H over the
    # free periods (zero elsewhere), the blocks of the inverse of the normal equations give
    #   z' (Z'WZ)^- z = 1/a_j + (W G W')_{jj} / a_j^2 - 2 (W G)_{j,t} / a_j + G_{t,t}.
    W, free = projection.W, projection.free
    G = np.zeros((W.shape[1], W.shape[1]))
    if len(free) > 0:
        G[np.ix_(free, free)] = dgetrs(*projection.H, np.eye(len(free)))[0]
    WG = W @ G
    ainv = projection.inverse_region_weight[:, None]
    return W * (ainv + ainv**2 * np.sum(WG * W, axis=1, keepdims=True) - 2 * ainv * WG + np.diag(G))


###########################################################################################
# Section 3: Second-stage outcomes and the ATT of an assignment                           #
###########################################################################################

class CovariateMeans(NamedTuple):
    own: np.ndarray          # (regions x covariates)
    by_period: np.ndarray    # (periods x covariates)
    pooled: np.ndarray


def treated_covariate_means(cells, treated, weighted):

    # Averages of the covariate means xbar_{r,t} of the treated regions' post-treatment cells,
    # weighted by the cells' observations if `weighted` and equally otherwise:
    #   own[r, :]        over the post-treatment periods of treated region r
    #   by_period[t, :]  over the treated regions, in post-treatment period t
    #   pooled           over all of those cells
    # A region without a treated cell, and a period without one, get the pooled means.
    weight = second_stage_weights(cells, treated, weighted) * cells.post
    region_weight, period_weight, total = weight.sum(axis=1), weight.sum(axis=0), weight.sum()
    region_total = np.einsum("jt,jtc->jc", weight, cells.xbar)
    period_total = np.einsum("jt,jtc->tc", weight, cells.xbar)
    with np.errstate(all="ignore"):
        pooled = region_total.sum(axis=0) / total
        own = np.where(region_weight[:, None] > 0, region_total / region_weight[:, None], pooled)
        by_period = np.where(period_weight[:, None] > 0, period_total / period_weight[:, None], pooled)
    return CovariateMeans(own, by_period, pooled)


def evaluation_points(cells, means, treated):

    # Covariate values at which every cell (j, t) is evaluated (see second_stage_outcomes), as
    # a (regions x periods x covariates) array
    post = cells.post[:, None]
    of_treated = np.where(post, cells.xbar, means.own[:, None, :])
    of_controls = np.where(post, means.by_period, means.pooled)
    return np.where(treated[:, None, None], of_treated, of_controls)


def second_stage_outcomes(cells, treated, included, weighted):

    # The outcome v_{j,t} of every cell in the second-stage regression. Without integration it
    # is lambda_{j,t}: for every ccc but "int" the covariate term gamma_{j,t}' x at any common x
    # is a region effect plus a period effect, which the regression absorbs.
    # Under ccc = "int" with covariates it is the cell's fitted outcome
    #   mu_{j,t}(x) = lambda_{j,t} + gamma_{j,t}' x
    # at covariate means of the treated regions after treatment, so that every comparison is
    # made for the population of the treated regions (Karim & Webb 2026, eqs. 46-47):
    #   treated region r, t >= g:   x = xbar_{r,t}, which gives the cell's mean outcome
    #   treated region r, t <  g:   x = the average of xbar_{r,t'} over r's periods t' >= g
    #   control region,   t >= g:   x = the average of xbar_{r,t} over the treated regions r
    #   control region,   t <  g:   x = the average of xbar_{r,t'} over all treated cells
    # Each cell gets the average of the covariate means it is compared at. As mu is linear in
    # x, without weights and with every region observed in every period beta is then exactly
    # the mean over treated regions r and periods t >= g of the integrated ATT(r,t) that takes
    # the average of the pre-treatment periods as its base.
    if cells.slopes.shape[2] == 0:
        return cells.lambda_
    means = treated_covariate_means(cells, treated & included, weighted)
    term = np.sum(cells.slopes * evaluation_points(cells, means, treated), axis=2)
    return cells.lambda_ + np.where(included[:, None] & cells.observed, term, 0.0)


def common_adoption_att(cells, treated, controls, weighted, projection=None):

    # The ATT of the `treated` regions against the `controls`: beta of the second-stage
    # regression on the cells of those regions (NaN if it is not identified). `projection` can
    # be passed when it has already been computed for these regions.
    included = treated | controls
    if projection is None:
        projection = two_way_projection(second_stage_weights(cells, included, weighted))
    return second_stage_coefficient(projection, second_stage_outcomes(cells, treated, included, weighted),
                                    treatment_indicator(cells, treated))


def policy_pool_weight(cells, treated, policy_weighting):

    # Weight of a policy with these treated regions in the pooled ATT across policies, from
    # its treated cells (as policy_pool_weights): 1, their observations, their number, or the
    # number of treated regions that have one
    if policy_weighting == "equal":
        return 1.0
    treated_cells = cells.observed & treated[:, None] & cells.post
    if policy_weighting == "treated_obs":
        return float(cells.n[treated_cells].sum())
    if policy_weighting == "treated_cells":
        return float(np.count_nonzero(treated_cells))
    return float(np.count_nonzero(treated_cells.any(axis=1)))


def common_adoption_estimates(cells, policy_code, n_policies, weighted, policy_weighting, active=None, projection=None):

    # Every estimate for one assignment: `policy_code` gives each region the code of its policy
    # (1 when policies play no role) or 0 if it is a control, and `active` switches regions off
    # (the jackknife deletions). Each policy's ATT comes from the regression on its own treated
    # regions and the controls. Returns the policies' ATTs (NaN where not identified) and their
    # weighted mean over the policies that have one, the pooled ATT; with one policy that is
    # its ATT.
    active = np.ones(len(policy_code), dtype=bool) if active is None else active
    controls = (policy_code == 0) & active
    att_p, omega = np.full(n_policies, np.nan), np.zeros(n_policies)
    for p in range(n_policies):
        treated = (policy_code == p + 1) & active
        if treated.any():
            att_p[p] = common_adoption_att(cells, treated, controls, weighted, projection=projection)
            omega[p] = policy_pool_weight(cells, treated, policy_weighting)
    defined = np.isfinite(att_p)
    top = np.sum(omega[defined] * att_p[defined]) / np.sum(omega[defined]) if defined.any() else np.nan
    return att_p, top


###########################################################################################
# Section 4: The estimates and their HC standard errors                                   #
###########################################################################################

def common_adoption_results(cells, policy_code, policy_names, by_policy, weighting, hc, policy, vcov_lambda=None, integration=None):

    # The table of results under common adoption, with the estimates and their HC standard
    # errors and p-values (the jackknife and the randomization inference fill their columns
    # later). Without policies it has one row, the aggregate ATT (agg_att). With a policy
    # aggregation it has the layout of agg = "policy": one row per policy with its ATT (att_p)
    # and, with `policy.pooled`, the pooled ATT across policies (att_pool) on the first row.
    weighted = weighting != "none"
    controls = policy_code == 0
    estimates = []
    for p in range(len(policy_names)):
        treated = policy_code == p + 1
        included = treated | controls
        projection = two_way_projection(second_stage_weights(cells, included, weighted))
        estimate = second_stage_regression(projection, second_stage_outcomes(cells, treated, included, weighted),
                                           treatment_indicator(cells, treated), hc)
        if not ismissing(estimate.att) and ismissing(estimate.se):
            estimate = estimate._replace(se=two_by_two_se(cells, treated, controls, vcov_lambda, integration))
        estimates.append(estimate)
    if all(ismissing(estimate.att) for estimate in estimates):
        raise DiDIntError("Could not estimate the ATT: the regression on region and period effects does not identify the treatment "
                          "effect. It needs treated and control regions that are observed both before and from the treatment time.")

    if not by_policy:
        results = {name: [missing] for name in ["agg_att", *estimator.inference_columns("agg_att"), "nperm"]}
        estimator.set_estimate(results, "agg_att", 0, estimates[0])
        return results

    results = estimator.init_results("policy", len(policy_names), pooled=policy.pooled)
    results["policy"] = list(policy_names)
    for row, estimate in enumerate(estimates):
        estimator.set_estimate(results, "att_p", row, estimate)

    # The pooled ATT across policies and its HC standard error, as under staggered adoption,
    # with the policies' weights from their treated cells
    region, period = np.nonzero(cells.observed & (policy_code > 0)[:, None] & cells.post)
    treated_table = pd.DataFrame({"region": [cells.regions[r] for r in region],
                                  "policy": [policy_names[policy_code[r] - 1] for r in region],
                                  "n_t": cells.n[region, period]})
    return estimator.policy_att_results(results, treated_table, "policy", weighting, hc, policy)


def two_by_two_se(cells, treated, controls, vcov_lambda, integration):

    # Edge-case standard error under common adoption. With one treated region, one control
    # region, one period before treatment and one after, the regression has four cells and
    # four coefficients and leaves no residuals. Its beta is then the difference in differences
    # of the four cells, the ATT(r,t) of the staggered case, and its variance can be recovered
    # from the first stage in the same way (see edge_case_se and edge_case_se_integrated).
    # Returns missing in any other case, and without the first-stage covariances (edgecase = False).
    if vcov_lambda is None:
        return missing
    regions = [*np.flatnonzero(treated), *np.flatnonzero(controls)]
    if not (treated.sum() == 1 and controls.sum() == 1 and len(cells.periods) == 2 and cells.post.sum() == 1):
        return missing
    if not cells.observed[regions].all():
        return missing
    (r_g1, r_t), (c_g1, c_t) = cells.lambda_index[regions]     # (the period before treatment comes first)
    if integration is None:
        return estimator.edge_case_se([(r_g1, r_t), (c_g1, c_t)], vcov_lambda)
    return estimator.edge_case_se_integrated(integration, (r_t, r_g1), (c_t, c_g1))


###########################################################################################
# Section 5: Jackknife                                                                    #
###########################################################################################

def common_adoption_jackknife(results, cells, policy_code, policy_names, by_policy, weighting, policy, refit=None):

    # Delete-one-region (cluster) jackknife of the second-stage regression (Karim, Webb, Austin
    # & Strumpf 2026, Section 5.1): each region is deleted in turn and every estimate is
    # recomputed without it, and the delete-one estimates give the CV3J standard error (see
    # jackknife_se_pval). Deleting a region leaves the other regions' first-stage estimates
    # unchanged under ccc = "int" and "region", or is taken to under truejack = False. With
    # truejack = True, `refit(h)` returns the cells from a first stage re-estimated without
    # region number h (the regions in their order, without h).
    # As under staggered adoption, a jackknife needs at least 2 treated and 2 control regions,
    # and a policy's ATT at least 2 treated regions of that policy and an estimate for every
    # deletion. The aggregate and pooled ATTs use the deletions that leave them defined.
    if np.count_nonzero(policy_code == 0) < 2 or np.count_nonzero(policy_code > 0) < 2:
        warn("Need at least 2 treated regions and 2 control regions to do jackknife procedure.")
        return results

    weighted = weighting != "none"
    R, n_policies = len(cells.regions), len(policy_names)
    policy_jacks, top_jacks = np.full((R, n_policies), np.nan), np.full(R, np.nan)
    for h in range(R):
        others = np.arange(R) != h
        if refit is None:
            policy_jacks[h], top_jacks[h] = common_adoption_estimates(cells, policy_code, n_policies, weighted, policy.weighting,
                                                                      active=others)
        else:
            policy_jacks[h], top_jacks[h] = common_adoption_estimates(refit(h), policy_code[others], n_policies, weighted,
                                                                      policy.weighting)

    if not by_policy:
        results["jknifese_agg_att"][0], results["jknifepval_agg_att"][0] = estimator.jackknife_se_pval(top_jacks, results["agg_att"][0])
        return results
    for p in range(n_policies):
        if (np.count_nonzero(policy_code == p + 1) >= 2 and not ismissing(results["att_p"][p])
                and np.isfinite(policy_jacks[:, p]).all()):
            results["jknifese_att_p"][p], results["jknifepval_att_p"][p] = estimator.jackknife_se_pval(policy_jacks[:, p],
                                                                                                       results["att_p"][p])
    if policy.pooled:
        results["jknifese_att_pool"][0], results["jknifepval_att_pool"][0] = estimator.jackknife_se_pval(top_jacks,
                                                                                                         results["att_pool"][0])
    return results


###########################################################################################
# Section 6: Randomization inference                                                      #
###########################################################################################

def common_adoption_ri(results, cells, policy_code, policy_names, by_policy, weighting, policy, nperm, ri_kernel_cutoff, seed):

    # Randomization inference (MacKinnon & Webb 2020) under common adoption: the treated
    # regions' labels (with their policies) are given to other regions, and every estimate is
    # recomputed for each alternative assignment. The draws, the statistic (the estimate
    # itself) and the p-values are those of the staggered case (see randomization_inference).
    # Under ccc = "int" with covariates the outcomes of the regression depend on which regions
    # are treated, so they are recomputed for every assignment; the first stage is not.
    weighted = weighting != "none"
    n_policies = len(policy_names)
    _, P, _ = engine.ri_assignment_draws((policy_code > 0).astype(int), policy_code, nperm, random.Random(seed))
    nperm = estimator.check_number_of_permutations(nperm, len(P))

    # With one policy every assignment uses all the regions, so the projection on region and
    # period effects is the same for all of them
    shared = None
    if n_policies == 1:
        shared = two_way_projection(second_stage_weights(cells, np.ones(len(cells.regions), dtype=bool), weighted))
    att_ri, att_ri_policy = np.empty(nperm), np.empty((nperm, n_policies))
    for b in range(nperm):
        att_ri_policy[b], att_ri[b] = common_adoption_estimates(cells, P[b], n_policies, weighted, policy.weighting, projection=shared)

    pvalue = estimator.ri_pvalue_function(nperm, ri_kernel_cutoff)
    if not by_policy:
        results["ri_pval_agg_att"][0] = pvalue(att_ri, results["agg_att"][0])
    else:
        for p in range(n_policies):
            results["ri_pval_att_p"][p] = pvalue(att_ri_policy[:, p], results["att_p"][p])
        if policy.pooled:
            results["ri_pval_att_pool"][0] = pvalue(att_ri, results["att_pool"][0])
    results["nperm"][0] = float(nperm)
    return results


def check_prior_to_common_ri(cells):

    # Randomization inference treats every region in turn, so every region needs data both
    # before and from the treatment time. Returns False, with a warning, if one does not.
    randomize = bool((cells.observed[:, cells.post].any(axis=1) & cells.observed[:, ~cells.post].any(axis=1)).all())
    if not randomize:
        warn("Randomization inference cannot be performed.\nNot every region has data both before and from the treatment time, "
             "which the randomization inference procedure needs.")
    return randomize


###########################################################################################
# Section 7: Warnings about what the first stage leaves undetermined                      #
###########################################################################################

def dropped_covariate_cells(fit, cells, policy_code, n_policies, weighted):

    # ccc = "int": the cells whose second-stage outcome depends on which covariates the cell's
    # regression drops, the common adoption counterpart of dropped_covariate_effects. A cell k
    # that drops covariates has slopes that its data do not determine along the vectors n of
    # its null space, and its fitted outcome at x is the same for all of those slopes if and
    # only if n' (x - xbar_k) = 0 (within the same tolerance). A treated cell from the treatment
    # period on is evaluated at its own means and is never affected.
    # Returns one entry (a CellEffect) per affected cell.
    if not fit.null_space:
        return []
    checks = estimator.NullSpaceChecks(fit)
    controls = policy_code == 0
    effects = []
    for p in range(n_policies):
        treated = policy_code == p + 1
        points = evaluation_points(cells, treated_covariate_means(cells, treated, weighted), treated)
        for number in fit.null_space:
            j, t = fit.cells.region[number], fit.cells.period[number]
            if not (treated[j] or controls[j]) or (treated[j] and cells.post[t]):
                continue
            for cell, covariates, collinear in checks.failures(np.array([number]), points[j, t]):
                effects.append(estimator.CellEffect(cells.regions[j], cells.periods[t], cell, covariates, collinear))
    return effects


def warn_dropped_covariates_common(fit, cells, policy_code, n_policies, weighted):

    # One warning with the number of cells found by dropped_covariate_cells and the covariates
    # responsible, worded like warn_dropped_covariates_int
    effects = dropped_covariate_cells(fit, cells, policy_code, n_policies, weighted)
    if not effects:
        return
    n_cells = len({effect.cell for effect in effects})
    covariate_list, reason, order = estimator.dropped_covariates_text(fit, effects)
    warn("Under ccc = \"int\", the ATT estimate rests on the assumption that some covariates have no effect in "
         f"{n_cells} region-period cell" + ("" if n_cells == 1 else "s") + f": {covariate_list}"
         f". These covariates {reason}, so their effects there cannot be estimated, yet the cells are "
         f"evaluated at covariate means of the treated regions, where the covariates take other values.{order}")


def warn_additive_identification_common(fit, cells, policy_code, n_policies, weighted):

    # ccc = "add": one warning if the first-stage regression leaves the ATT undetermined, the
    # common adoption counterpart of warn_additive_identification. The ATT is linear in the
    # lambdas, so its change when the lambdas move along one of the directions that the first
    # stage leaves open is the regression's beta for the shifts themselves. Nothing is said
    # when no direction changes an estimate by more than IDENTIFICATION_RTOL times the largest
    # shift of a lambda.
    if not fit.lambda_shifts:
        return
    controls = policy_code == 0
    regressions = []
    for p in range(n_policies):
        treated = policy_code == p + 1
        regressions.append((two_way_projection(second_stage_weights(cells, treated | controls, weighted)),
                            treatment_indicator(cells, treated)))
    affecting = []
    for direction in fit.lambda_shifts:
        shift = np.where(cells.observed, direction.shift[cells.lambda_index], 0.0)
        changes = [second_stage_coefficient(projection, shift, D) for projection, D in regressions]
        if any(abs(change) > IDENTIFICATION_RTOL * np.max(np.abs(direction.shift)) for change in changes):
            affecting.append(direction)
    if not affecting:
        return
    opening, causes = estimator.additive_warning_text(fit)
    warn(f"{opening}The ATT estimate is affected: it depends on the solution used. Covariates involved: "
         f"{estimator.involved_covariates(affecting)}.{causes}")


###########################################################################################
# Section 8: The whole second stage, as didint() calls it                                 #
###########################################################################################

def common_adoption_second_stage(lambda_df, covariate_fit, vcov_lambda, observations, treatment_time, policy, by_policy, ccc,
                                 integration, weighting, hc, truejack, nperm, ri_kernel_cutoff, seed):

    # The table of results under common adoption: the estimates with their HC standard errors,
    # then the jackknife and the randomization inference. `policy.labels` gives the policy of
    # every treated region; every other region is a control. Also returns whether the
    # randomization inference could be performed.
    cells = common_adoption_cells(lambda_df, observations.cells, treatment_time, integration=integration)
    policy_names = sorted(set(policy.labels.values()))
    policy_code = np.array([policy_names.index(policy.labels[r]) + 1 if r in policy.labels else 0 for r in cells.regions])
    weighted = weighting != "none"

    # Warn where the data leave the ATT undetermined, as under staggered adoption
    if integration is not None:
        warn_dropped_covariates_common(integration, cells, policy_code, len(policy_names), weighted)
    if ccc == "add":
        warn_additive_identification_common(covariate_fit, cells, policy_code, len(policy_names), weighted)

    results = common_adoption_results(cells, policy_code, policy_names, by_policy, weighting, hc, policy,
                                      vcov_lambda=vcov_lambda, integration=integration)

    # With truejack the first stage is re-estimated without the deleted region. That decides
    # anew which collinear covariates to drop and does not repeat the full sample's warnings.
    def refit(h):
        data_h = observations.without(cells.regions[h])
        lambda_h, _, _ = first_stage(data_h, ccc, warn=False)
        return common_adoption_cells(lambda_h, data_h.cells, treatment_time)

    results = common_adoption_jackknife(results, cells, policy_code, policy_names, by_policy, weighting, policy,
                                        refit=refit if truejack else None)

    randomize = check_prior_to_common_ri(cells)
    if randomize:
        results = common_adoption_ri(results, cells, policy_code, policy_names, by_policy, weighting, policy,
                                     nperm, ri_kernel_cutoff, seed)
    return results, randomize
