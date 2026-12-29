"""Slow reference for the batched engine: the estimates for one assignment at a time, in closed form and with plain loops,
from a dictionary of long differences."""

import math

import numpy as np

from didintpy import estimate_didint as est


class Loops:

    def __init__(self, long_diffs, cells, regions, weighting, use_pre_controls, fit=None):
        self.lookup = {(row.region, row.t, row.g1): row for row in long_diffs.itertuples() if not math.isnan(row.diff)}
        self.cells = list(cells.itertuples())
        self.regions, self.weighting, self.use_pre_controls, self.fit = regions, weighting, use_pre_controls, fit

    def slope_change(self, d):
        return self.fit.slopes[d.index_t] - self.fit.slopes[d.index_g1]

    def att_rts(self, times, policies, without=None):
        """ATT(r,t)'s for the assignment `times` (region: treatment period; other regions are never treated), with the region
        `without` deleted: ATT(r,t) = diff_r - sum_c v_c diff_c / sum_c v_c over the controls of the cell, which are the
        never-treated regions and, with use_pre_controls, regions not yet treated at t. Under ccc = "int" with covariates
        (`fit` given) every long difference is evaluated at r's covariate means in t (DID-INT paper, eqs. 46-47)."""
        rows = []
        for cell in self.cells:
            controls = [self.lookup[c, cell.t, cell.g1] for c in self.regions
                        if c != without and (c, cell.t, cell.g1) in self.lookup
                        and (c not in times or (self.use_pre_controls and cell.t < times[c]))]
            if not controls:
                continue
            v = [d.n if self.weighting in ("diff", "both") else 1.0 for d in controls]
            for r in self.regions:
                if r == without or times.get(r) != cell.gvar or (r, cell.t, cell.g1) not in self.lookup:
                    continue
                own = self.lookup[r, cell.t, cell.g1]
                x = None if self.fit is None else self.fit.xbar[own.index_t]
                change = [d.diff + (0.0 if x is None else self.slope_change(d) @ x) for d in [own, *controls]]
                att = change[0] - sum(w * c for w, c in zip(v, change[1:])) / sum(v)
                rows.append({"region": r, "gvar": cell.gvar, "t": cell.t, "g1": cell.g1, "periods_post_treat": cell.periods_post_treat,
                             "policy": policies[r], "att": att, "n_t": own.n_t,
                             "u": own.n_t if self.weighting in ("att", "both") else 1.0})
        return rows

    def sub_aggregates(self, rows, agg):
        """The weighted mean ATT and the weight in the aggregate of every group with at least one ATT(r,t), by group key."""
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row[column] for column in est.group_columns(agg)), []).append(row)
        return {key: self.mean(group) for key, group in groups.items()}

    def mean(self, group):
        u = [row["u"] for row in group]
        return sum(w * row["att"] for w, row in zip(u, group)) / sum(u), sum(row["n_t"] for row in group)

    def aggregate(self, sub):
        """The weighted mean of the sub-aggregates that are defined, NaN if there are none."""
        if not sub:
            return math.nan
        atts, weights = zip(*sub)
        return np.average(atts, weights=weights if self.weighting in ("att", "both") else None)

    def policy_aggregates(self, sub, rows, policies, policy_weighting):
        """Each policy's ATT and the pooled ATT over the policies that have one."""
        att_p, omega = [], []
        for p in policies:
            att_p.append(self.aggregate([value for key, value in sub.items() if key[0] == p]))
            own = [row for row in rows if row["policy"] == p]
            omega.append({"equal": 1.0, "treated_obs": sum(row["n_t"] for row in own), "treated_cells": len(own),
                          "treated_regions": len({row["region"] for row in own})}[policy_weighting])
        defined = [j for j in range(len(policies)) if not math.isnan(att_p[j])]
        pooled = np.average([att_p[j] for j in defined], weights=[omega[j] for j in defined]) if defined else math.nan
        return att_p, pooled

    def region_level_draw(self, rows, keys, observed_times, agg, stand_ins):
        """Statistics of agg = "region" and "rgt" for one draw, in which the region stand_ins[r] takes the place of treated
        region r in every period."""
        statistics = []
        for key in keys:
            r = key[0]
            group = [row for row in rows if row["region"] == stand_ins[r] and row["gvar"] == observed_times[r]
                     and (agg == "region" or row["t"] == key[2])]
            statistics.append(self.mean(group) if group else (math.nan, 0))
        return [att for att, _ in statistics], self.aggregate([s for s in statistics if not math.isnan(s[0])])
