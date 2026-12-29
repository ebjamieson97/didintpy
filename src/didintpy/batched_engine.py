###########################################################################################
# batched_engine.py: the estimates for many treatment assignments at once                 #
#                                                                                         #
#   Section 1: The engine's data                                                          #
#   Section 2: Permutations of the treatment assignment                                   #
#   Section 3: Estimates for every assignment                                             #
#   Section 4: Randomization inference for "region" and "rgt"                             #
#                                                                                         #
# The jackknife and the randomization inference recompute every estimate many times: once #
# per deleted region, once per permutation of the treatment assignment. Every estimate is #
# a weighted mean of ATT(r,t)'s, and for any assignment of treatment times to regions     #
#   ATT(r,t) = Delta_{r,t} - sum_c v_c Delta_{c->r,t} / sum_c v_c                         #
# (Karim & Webb 2026, eq. 48) is built from first-stage quantities that do not depend on  #
# the assignment: the lambdas, the slopes and the covariate means. The engine stores      #
# those once, as (region x cell) matrices, and evaluates all assignments at once: one row #
# of the assignment matrix `L` per assignment, a few matrix products per (g,t) cell.      #
###########################################################################################

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import estimate_didint as estimator
from .data_checks import DEFAULT_POLICY

###########################################################################################
# Section 1: The engine's data                                                            #
###########################################################################################

# Label of a never-treated region in an assignment matrix. Treated regions carry the code of
# their treatment period, which is positive and ordered like the dates.
NEVER_TREATED = 0


def period_code(date):
    return date.toordinal()


@dataclass
class EngineData:

    # First-stage quantities per region (rows, in the fixed order `regions`) and cell (columns, the
    # rows of `cells`). Entries without a long difference are zero and flagged in `valid`.
    regions: list
    cells: pd.DataFrame      # gvar, t, g1, periods_post_treat of each (g,t) cell
    cohort: list             # period code of each cell's cohort g
    period: list             # period code of each cell's period t
    Dlambda: np.ndarray      # intercept differences lambda_{r,t} - lambda_{r,g1}
    Dint: np.ndarray         # a region's own integrated long difference (Karim & Webb 2026, eq. 46)
    DGamma: np.ndarray       # (cells x regions x covariates): slope differences gamma_{r,t} - gamma_{r,g1}
    Xb: np.ndarray           # (cells x regions x covariates): covariate means xbar_{r,t}
    V: np.ndarray            # weight v of a region's long difference as a control
    U: np.ndarray            # weight u of a region's ATT(r,t) in its sub-aggregate
    NT: np.ndarray           # n_{r,t}, which weight the sub-aggregates in the aggregate
    valid: np.ndarray        # the region has a long difference in the cell


def build_engine(long_diffs, cells, regions, weighting, integration=None):

    # Precompute the engine's matrices from the long differences of every region in every cell.
    # `integration` is only given under ccc = "int" with covariates: for every other ccc the
    # covariate term of the integrated long differences cancels in ATT(r,t), so DGamma and Xb
    # stay empty and the engine skips them, which changes nothing in the results.
    R, K = len(regions), len(cells)
    p = 0 if integration is None else len(integration.covariates)
    Dlambda, N, NT = np.zeros((R, K)), np.zeros((R, K)), np.zeros((R, K))
    valid = np.zeros((R, K), dtype=bool)

    # The position (region, cell) of every long difference that is not missing and that belongs
    # to one of the regions and cells
    region_row = {r: i for i, r in enumerate(regions)}
    cell_column = {key: k for k, key in enumerate(zip(cells["t"], cells["g1"]))}
    i = np.array([region_row.get(r, -1) for r in long_diffs["region"]], dtype=int)
    k = np.array([cell_column.get(key, -1) for key in zip(long_diffs["t"], long_diffs["g1"])], dtype=int)
    used = (i >= 0) & (k >= 0) & long_diffs["diff"].notna().to_numpy()
    i, k = i[used], k[used]
    valid[i, k] = True
    Dlambda[i, k] = long_diffs["diff"].to_numpy()[used]
    N[i, k] = long_diffs["n"].to_numpy()[used]
    NT[i, k] = long_diffs["n_t"].to_numpy()[used]
    Dint = Dlambda.copy()
    DGamma, Xb = np.zeros((K, R, p)), np.zeros((K, R, p))
    if p > 0:
        index_t, index_g1 = long_diffs["index_t"].to_numpy()[used], long_diffs["index_g1"].to_numpy()[used]
        DGamma[k, i] = integration.slopes[index_t] - integration.slopes[index_g1]
        Xb[k, i] = integration.xbar[index_t]
        Dint += np.sum(DGamma * Xb, axis=2).T

    # Control weights v = n under weighting = "diff"/"both", else 1, and the weights u of the
    # ATT(r,t)'s within their sub-aggregates (see treated_unit_weights)
    V = N if weighting in ("diff", "both") else np.ones((R, K))
    U = estimator.treated_unit_weights(NT, weighting)
    return EngineData(list(regions), cells, [period_code(g) for g in cells["gvar"]], [period_code(t) for t in cells["t"]],
                      Dlambda, Dint, DGamma, Xb, V, U, NT, valid)


def assignment_row(regions, treatment_time, policy_label, policy_code):

    # One assignment in the engine's coding: for each region its treatment period (NEVER_TREATED
    # if it has none) and the code of its policy (0 if it has none)
    L = np.array([period_code(treatment_time[r]) if r in treatment_time else NEVER_TREATED for r in regions])
    P = np.array([policy_code[policy_label[r]] if r in treatment_time else 0 for r in regions])
    return L, P


def policy_coding(results, agg, policy_labels):

    # Integer codes of the policies, from 1. The policies that have estimates come first, in the
    # order of the results, so that code j is the j-th reported policy; a policy without any
    # estimate still gets its own code, so that the draws keep it apart from the others. A
    # non-policy aggregation has the single default policy (every treated region carries it).
    names = list(dict.fromkeys(results["policy"])) if estimator.is_policy_agg(agg) else [DEFAULT_POLICY]
    others = sorted(set(policy_labels.values()) - set(names))
    return names, {name: code for code, name in enumerate(names + others, start=1)}


###########################################################################################
# Section 2: Permutations of the treatment assignment                                     #
#                                                                                         #
# An assignment gives every region a label: its (treatment period, policy), or "never     #
# treated". The alternative assignments are the distinct rearrangements of the observed   #
# labels across regions. They are numbered 0, 1, 2, ... in lexicographic order, so that   #
# drawing distinct integers gives distinct assignments: a multiset-permutation ranking    #
# (see Knuth, The Art of Computer Programming, Vol. 4A, Section 7.2.1.2). Python's        #
# integers have no maximum, so the numbers are exact however many arrangements exist.     #
###########################################################################################

def n_arrangements(counts):

    # Number of distinct arrangements of a multiset with these label counts
    total = math.factorial(sum(counts))
    for c in counts:
        total //= math.factorial(c)
    return total


def unrank_arrangement(k, counts, total=None):

    # The k-th arrangement (0-based, lexicographic order) of a multiset with counts[j] copies
    # of label j: a list with the label of each position. Of the
    # `total` arrangements of what is left, total * counts[j] / remaining start with label j;
    # skip those blocks until k falls inside one.
    counts = list(counts)
    remaining = sum(counts)
    total = n_arrangements(counts) if total is None else total
    arrangement = []
    while remaining > 0:
        for j, count in enumerate(counts):
            if count == 0:
                continue
            block = total * count // remaining
            if k < block:
                arrangement.append(j)
                counts[j] -= 1
                total = block
                break
            k -= block
        remaining -= 1
    return arrangement


def rank_arrangement(arrangement, counts):

    # Position (0-based) of an arrangement in the order unrank_arrangement uses; needed once,
    # to exclude the observed assignment from the draws
    counts = list(counts)
    remaining = sum(counts)
    total = n_arrangements(counts)
    position = 0
    for label in arrangement:
        for j in range(label):
            position += total * counts[j] // remaining
        total = total * counts[label] // remaining
        counts[label] -= 1
        remaining -= 1
    return position


def floyd_sample(M, B, rng):

    # B distinct integers drawn uniformly from 0, ..., M-1 in exactly B steps (Bentley & Floyd
    # 1987, "Programming pearls: a sample of brilliance", CACM 30(9))
    chosen = set()
    sample = []
    for j in range(M - B, M):
        candidate = rng.randint(0, j)
        value = j if candidate in chosen else candidate
        chosen.add(value)
        sample.append(value)
    return sample


def ri_assignment_draws(L_observed, P_observed, nperm, rng):

    # Alternative assignments for randomization inference: rearrangements of the regions' joint
    # (treatment period, policy) labels, so a region's policy and treatment time move together,
    # never equal to the observed assignment. If there are at most `nperm` alternatives they are
    # all enumerated (exact randomization inference); otherwise `nperm` distinct ones are drawn
    # uniformly, as integers by Floyd's algorithm (Bentley & Floyd 1987) that are then unranked
    # into arrangements. The numbering of arrangements is one-to-one, so uniform integers give
    # uniform assignments. The observed assignment is left out by drawing from one integer
    # fewer and adding 1 to every draw at or above the observed assignment's own number.
    # Returns the draws as matrices L and P (one row per draw, one column per region) and
    # whether every alternative was enumerated.
    observed = list(zip(L_observed.tolist(), P_observed.tolist()))
    labels = sorted(set(observed))
    arrangement = [labels.index(label) for label in observed]
    counts = [arrangement.count(j) for j in range(len(labels))]
    n_total = n_arrangements(counts)
    n_alternatives = n_total - 1
    observed_rank = rank_arrangement(arrangement, counts)

    exact = n_alternatives <= nperm
    ranks = range(n_alternatives) if exact else floyd_sample(n_alternatives, nperm, rng)
    # (numbers at or above the observed one are shifted past it)
    drawn = np.array([unrank_arrangement(number + (number >= observed_rank), counts, n_total) for number in ranks],
                     dtype=int).reshape(len(ranks), len(observed))
    periods, policies = np.array(labels).T
    return periods[drawn], policies[drawn], exact


###########################################################################################
# Section 3: Estimates for every assignment                                               #
###########################################################################################

class EngineEstimates(NamedTuple):

    # The estimates for every assignment, one row per assignment
    sub: np.ndarray      # the sub-aggregates, in the order of the rows of the results (NaN if undefined)
    att_p: np.ndarray    # each policy's ATT
    top: np.ndarray      # the aggregate ATT, or for a policy aggregation the pooled ATT across policies


def engine_cell(engine, k, L, active, use_pre_controls):

    # ATT(r,t) in cell k = (g, t), for every assignment (row of L) and every region (column)
    # that the assignment treats in period g. Controls are the never-treated regions and, with
    # use_pre_controls, the regions not yet treated at t. The control
    # mean for a treated region r is a + bb' xbar_{r,t}: a is the weighted mean of the controls'
    # intercept differences, bb that of their slope differences, so integrating over r's
    # covariates (Karim & Webb 2026, eq. 47) costs one more matrix product. `active` switches
    # regions off as treated regions and as controls (the jackknife deletions).
    # Returns Tm, which marks the (assignment, region) pairs that have an ATT(r,t), and the
    # ATT(r,t)'s, set to 0 where Tm is False.
    g, t = engine.cohort[k], engine.period[k]
    valid = engine.valid[:, k]
    controls = L == NEVER_TREATED
    if use_pre_controls:
        controls |= L > t
    controls &= valid
    treated = (L == g) & valid
    if active is not None:
        controls &= active
        treated &= active

    Cm = controls.astype(float)
    v = engine.V[:, k]
    WC = Cm @ v
    # Without a control there is no ATT(r,t)
    has_control = WC > 0
    scale = np.divide(1.0, WC, out=np.zeros_like(WC), where=has_control)
    a = (Cm @ (v * engine.Dlambda[:, k])) * scale
    ATTst = engine.Dint[:, k] - a[:, None]
    if engine.DGamma.shape[2] > 0:
        bb = (Cm @ (v[:, None] * engine.DGamma[k])) * scale[:, None]
        ATTst -= bb @ engine.Xb[k].T
    Tm = treated & has_control[:, None]
    return Tm, np.where(Tm, ATTst, 0.0)


def ratio(num, den):

    # num / den, NaN where den is zero
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


def weighted_mean_of_defined(values, weights):

    # Row by row, the weighted mean of the entries of `values` that are defined (not NaN);
    # NaN for a row without any
    defined = ~np.isnan(values)
    w = weights * defined
    return ratio(np.sum(w * np.where(defined, values, 0.0), axis=1), np.sum(w, axis=1))


def level2_weights(nt, weighting):

    # Weights of the sub-aggregates in the aggregate ATT: their sums of n_t under weighting =
    # "att"/"both", equal otherwise
    return nt if weighting in ("att", "both") else np.ones_like(nt)


def cell_groups(cells, agg):

    # Group of each (g,t) cell under a cell-based aggregation: its cohort, event time, calendar
    # period or the cell itself. For the policy aggregations these are the groups within a
    # policy ("policy" has a single one). Returns each cell's group index and the group keys.
    columns = [col for col in estimator.group_columns(agg) if col != "policy"]
    cell_keys = list(zip(*(cells[col] for col in columns))) if columns else [()] * len(cells)
    group_keys = list(dict.fromkeys(cell_keys))
    return [group_keys.index(key) for key in cell_keys], group_keys


def grouped_estimates(engine, results, agg, weighting, use_pre_controls, L, P, active, policy_names, policy_weighting):

    # Estimates of a cell-based aggregation ("simple", "cohort", "time", "calendar" and the
    # policy aggregations) for every assignment. An ATT(r,t) belongs to the
    # group of its cell within the policy of its region; the non-policy aggregations are the
    # one-policy case. Per group: num = sum of u ATT(r,t), den = sum of u, nt = sum of n_t.
    # A sub-aggregate is num / den, a policy's ATT the weighted mean of its defined
    # sub-aggregates, and the pooled ATT the weighted mean of the policies' ATTs.
    B, R = L.shape
    cell_group, group_keys = cell_groups(engine.cells, agg)
    n_groups, n_policies = len(group_keys), len(policy_names)
    num, den, nt, n_att = (np.zeros((B, n_groups, n_policies)) for _ in range(4))
    has_att = np.zeros((B, R), dtype=bool)
    in_policy = [P == p for p in range(1, n_policies + 1)]
    for k, c in enumerate(cell_group):
        Tm, ATTst = engine_cell(engine, k, L, active, use_pre_controls)
        has_att |= Tm
        for p in range(n_policies):
            Tp = (Tm & in_policy[p]).astype(float)
            num[:, c, p] += (Tp * ATTst) @ engine.U[:, k]
            den[:, c, p] += Tp @ engine.U[:, k]
            nt[:, c, p] += Tp @ engine.NT[:, k]
            n_att[:, c, p] += Tp.sum(axis=1)
    sub_groups = ratio(num, den)

    # Each policy's ATT_p; with one policy, the aggregate ATT
    att_p = np.column_stack([weighted_mean_of_defined(sub_groups[:, :, p], level2_weights(nt[:, :, p], weighting))
                             for p in range(n_policies)])

    # Pooled ATT across the policies that have an estimate, with the weights omega_p
    # recomputed from the assignment's own ATT(r,t)'s: equal, the policy's treated observations,
    # its number of ATT(r,t)'s, or its number of treated regions
    if estimator.is_policy_agg(agg):
        if policy_weighting == "equal":
            omega = np.ones((B, n_policies))
        elif policy_weighting == "treated_obs":
            omega = nt.sum(axis=1)
        elif policy_weighting == "treated_cells":
            omega = n_att.sum(axis=1)
        else:
            omega = np.column_stack([np.sum(has_att & in_policy[p], axis=1) for p in range(n_policies)]).astype(float)
        top = weighted_mean_of_defined(att_p, omega)
    else:
        top = att_p[:, 0]

    # Sub-aggregates in the order of the results rows
    n_rows = len(results["nperm"])
    sub = np.full((B, n_rows), np.nan)
    group_index = {key: c for c, key in enumerate(group_keys)}
    for i in range(n_rows):
        key, p = estimator.result_key(results, i, agg), 0
        if estimator.is_policy_agg(agg):
            p, key = policy_names.index(key[0]), key[1:]
        if key in group_index:
            sub[:, i] = sub_groups[:, group_index[key], p]
    return EngineEstimates(sub, att_p, top)


def region_sums(engine, L, active, use_pre_controls):

    # For every assignment (row) and region (column): the sums over the region's ATT(r,t)'s of
    # u ATT(r,t), of u and of n_t. A region has ATT(r,t)'s only in the cells of the cohort the
    # assignment gives it, so num / den is its u-weighted mean ATT (the "region" sub-aggregate).
    num, den, nt = np.zeros(L.shape), np.zeros(L.shape), np.zeros(L.shape)
    for k in range(len(engine.cells)):
        Tm, ATTst = engine_cell(engine, k, L, active, use_pre_controls)
        u = Tm * engine.U[:, k]
        num += u * ATTst
        den += u
        nt += Tm * engine.NT[:, k]
    return num, den, nt


def result_regions(engine, results):

    # Position of the region of each results row in the engine's region order (None if absent)
    position = {r: i for i, r in enumerate(engine.regions)}
    return [position.get(r) for r in results["region"]]


def result_cells(engine, results):

    # Cell of each results row of agg = "rgt"
    position = {key: k for k, key in enumerate(zip(engine.cells["gvar"], engine.cells["t"]))}
    return [position.get(key) for key in zip(results["gvar"], results["t"])]


def region_estimates(engine, results, agg, weighting, use_pre_controls, L, active):

    # Estimates of the region-level aggregations for every assignment, each region keeping its
    # own estimates (used by the jackknife; randomization inference uses stand-in regions
    # instead, see region_level_ri_estimates). "region": a region's u-weighted mean ATT(r,t);
    # "rgt": the ATT(r,t) itself. Returns the sub-aggregates in the order of the results rows
    # (NaN if undefined) and the aggregate ATT, the weighted mean of all defined
    # sub-aggregates.
    B, n_rows = len(L), len(results["nperm"])
    row_region = result_regions(engine, results)
    sub = np.full((B, n_rows), np.nan)
    if agg == "region":
        num, den, nt = region_sums(engine, L, active, use_pre_controls)
        sub_regions = ratio(num, den)
        for i, r in enumerate(row_region):
            if r is not None:
                sub[:, i] = sub_regions[:, r]
        return sub, weighted_mean_of_defined(sub_regions, level2_weights(nt, weighting))

    row_cell = result_cells(engine, results)
    top_num, top_den = np.zeros(B), np.zeros(B)
    for k in range(len(engine.cells)):
        Tm, ATTst = engine_cell(engine, k, L, active, use_pre_controls)
        w = engine.NT[:, k] if weighting in ("att", "both") else np.ones(L.shape[1])
        top_num += ATTst @ w
        top_den += Tm @ w
        for i in range(n_rows):
            if row_cell[i] == k and row_region[i] is not None:
                sub[:, i] = np.where(Tm[:, row_region[i]], ATTst[:, row_region[i]], np.nan)
    return sub, ratio(top_num, top_den)


def engine_estimates(engine, results, agg, weighting, use_pre_controls, L, P, active=None, policy_names=(DEFAULT_POLICY,),
                     policy_weighting="equal"):

    # Every estimate of the chosen aggregation for every assignment: row b of each output
    # belongs to row b of L (treatment periods) and P (policies). At the observed assignment
    # it reproduces the estimates of sub_aggregate_results, aggregate_att and policy_att_results.
    if agg in ("region", "rgt"):
        sub, top = region_estimates(engine, results, agg, weighting, use_pre_controls, L, active)
        return EngineEstimates(sub, top[:, None], top)
    return grouped_estimates(engine, results, agg, weighting, use_pre_controls, L, P, active, list(policy_names), policy_weighting)


###########################################################################################
# Section 4: Randomization inference for "region" and "rgt"                               #
#                                                                                         #
# These aggregations have one treated region per sub-aggregate, and a permutation does not#
# say which region takes the place of which treated region. So in every permutation each  #
# observed treated region gets a stand-in: a region picked at random among those that the #
# permutation gives its treatment time.                                                   #
###########################################################################################

def draw_stand_ins(L, has_att, cohorts, rng):

    # For each draw (row) and each observed treated region (column, with observed cohort
    # cohorts[j]): one region picked at random among those the draw assigns that cohort and
    # that have an ATT(r,t) in the draw; -1 if there is none. That region stands in for the
    # treated region in every period.
    picks = np.full((len(L), len(cohorts)), -1)
    for j, g in enumerate(cohorts):
        eligible = (L == g) & has_att
        for b in range(len(L)):
            candidates = np.flatnonzero(eligible[b])
            if len(candidates) > 0:
                picks[b, j] = candidates[rng.randrange(len(candidates))]
    return picks


def region_level_ri_estimates(engine, results, agg, weighting, use_pre_controls, L, observed_cohort, rng, picks=None):

    # Placebo statistics of agg = "region" and "rgt". For each observed
    # treated region i with cohort g_i, every draw picks one region at random among those it
    # assigns g_i; that region stands in for i in every period. The statistic is the stand-in's
    # u-weighted mean ATT(r,t) ("region") or its ATT(r,t) in each of i's periods ("rgt"), and the
    # aggregate is the weighted mean of the draw's statistics. `picks` fixes the
    # stand-ins instead of drawing them (for tests).
    B, n_rows = len(L), len(results["nperm"])
    num, den, nt = region_sums(engine, L, None, use_pre_controls)
    treated = list(dict.fromkeys(results["region"]))
    if picks is None:
        picks = draw_stand_ins(L, den > 0, [period_code(observed_cohort[r]) for r in treated], rng)
    row_treated = [treated.index(r) for r in results["region"]]

    stats = np.full((B, n_rows), np.nan)
    level2 = np.zeros((B, n_rows))
    draws = np.arange(B)
    if agg == "region":
        sub_regions = ratio(num, den)
        for i in range(n_rows):
            stand_in = picks[:, row_treated[i]]
            found = stand_in >= 0
            stats[found, i] = sub_regions[draws[found], stand_in[found]]
            level2[found, i] = nt[draws[found], stand_in[found]]
    else:
        row_cell = result_cells(engine, results)
        for k in sorted(set(row_cell)):
            Tm, ATTst = engine_cell(engine, k, L, None, use_pre_controls)
            for i in range(n_rows):
                if row_cell[i] != k:
                    continue
                stand_in = picks[:, row_treated[i]]
                found = (stand_in >= 0) & Tm[draws, stand_in]
                stats[found, i] = ATTst[draws[found], stand_in[found]]
                level2[found, i] = engine.NT[stand_in[found], k]
    top = weighted_mean_of_defined(stats, level2_weights(level2, weighting))
    return EngineEstimates(stats, top[:, None], top)
