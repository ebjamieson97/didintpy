"""Shared pieces of the tests: the test panel, calls of didint() and didint_plot(), and comparisons.

The panel (data/panel.csv) has 12 regions observed 2001-2008, cohorts 2004 (s01, s02), 2006 (s03, s04) and 2007 (s05),
seven never-treated regions, and covariates x1 (continuous) and x2 (binary) whose distributions drift over time at
region-specific rates.
"""

import math
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import didintpy as package  # noqa: F401 (used by the tests that import * from here)
from didintpy import DiDIntWarning, didint, didint_plot
from didintpy import batched_engine as engine  # noqa: F401
from didintpy import common_computation as first
from didintpy import estimate_didint as est

DATA = Path(__file__).parent / "data"
PANEL = pd.read_csv(DATA / "panel.csv")
TREATED = ["s01", "s02", "s03", "s04", "s05"]
TIMES = [2004, 2004, 2006, 2006, 2007]
COHORTS = dict(zip(TREATED, TIMES))
CONTROLS = ["s06", "s07", "s08", "s09", "s10", "s11", "s12"]
COVARIATES = ["x1", "x2"]
# Policy A: s01, s02 (2004) and s05 (2007); policy B: s03, s04 (2006)
POLICIES = ["A", "A", "B", "B", "A"]

AGGS = ["cohort", "simple", "region", "rgt", "time", "calendar"]
POLICY_AGGS = ["policy", "policy_gt", "policy_cohort", "policy_calendar", "policy_time"]
WEIGHTINGS = ["both", "att", "diff", "none"]
POLICY_WEIGHTINGS = ["equal", "treated_obs", "treated_cells", "treated_regions"]


def suffix_of(agg):
    return est.SUB_AGG_SPECS[agg].suffix


def quietly(function, *args, **kwargs):
    """Call a function without its warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiDIntWarning)
        return function(*args, **kwargs)


def warnings_of(function, *args, **kwargs):
    """The package's warnings that a call raises, as strings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **kwargs)
    return [str(w.message) for w in caught if issubclass(w.category, DiDIntWarning)]


def run(data=PANEL, *, treated_regions=TREATED, treatment_times=TIMES, nperm=9, seed=1234, **kwargs):
    """didint() on the panel (or data like it), quietly."""
    return quietly(didint, "y", "region", "year", data, treated_regions=treated_regions, treatment_times=treatment_times,
                   nperm=nperm, seed=seed, **kwargs)


def table(*args, **kwargs):
    """The wide table of run()."""
    return run(*args, **kwargs).table


def plot_data(data=PANEL, *, treated_regions=TREATED, treatment_times=TIMES, covariates=COVARIATES, **kwargs):
    """didint_plot() on the panel, quietly."""
    return quietly(didint_plot, "y", "region", "year", data, treated_regions=treated_regions, treatment_times=treatment_times,
                   covariates=covariates, **kwargs)


def numbers(values):
    """A column as floats, with NaN for missing values."""
    return np.array([math.nan if value is pd.NA else float(value) for value in values])


def close(a, b, atol=1e-10, rtol=0.0):
    """Whether two columns are equal within a tolerance, with NaN and missing values in the same places."""
    a, b = numbers(a), numbers(b)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def all_missing(values):
    return all(value is pd.NA for value in values)


def same_table(a, b):
    """Whether two tables are identical, missing values and NaN kept apart."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False

    def same(x, y):
        if x is pd.NA or y is pd.NA:
            return x is y
        return x == y or (x != x and y != y)

    return all(same(x, y) for column in a for x, y in zip(a[column], b[column]))


def same_plot(a, b):
    fields = ["conditional", "conditional2", "integrated", "integrated2", "event", "event_lambdas"]
    return a.specs == b.specs and all(same_table(getattr(a, name), getattr(b, name)) for name in fields)


def of_region(data, *regions):
    return data[data["region"].isin(regions)].reset_index(drop=True)


# The first stage and the long differences, called as didint() calls them


def observations_of(data, covariates=()):
    prepared = pd.DataFrame({"region_71X9yTx": data["region"].astype(str).astype(object),
                             "time_71X9yTx": pd.to_datetime(data["year"].astype(str) + "-01-01"),
                             "outcome_71X9yTx": data["y"].astype(float)})
    for cov in covariates:
        prepared[cov] = data[cov].astype(float)
    return first.build_observations(prepared, list(covariates))


def dates_of(data):
    dates = [date(int(year), 1, 1) for year in sorted(data["year"].unique())]
    return dates, {d: i for i, d in enumerate(dates)}


def first_stage_of(data, ccc, covariates, edgecase=False, treated_regions=("A",), treatment_times=(2002,), **kwargs):
    """The lambdas, their covariances and the CovariateFit of the first stage."""
    dates, time_to_index = dates_of(data)
    return first.first_stage(observations_of(data, covariates), ccc, "hc1", edgecase, time_to_index=time_to_index,
                             treatment_times=[date(year, 1, 1) for year in treatment_times], match_to_these_dates=dates,
                             treated_regions=list(treated_regions), use_pre_controls=False, **kwargs)


def long_differences(data, lambda_df, cells, treated_regions=TREATED, treatment_times=TIMES, use_pre_controls=False):
    dates, time_to_index = dates_of(data)
    return est.construct_diff_df(lambda_df, cells, list(treated_regions), [date(year, 1, 1) for year in treatment_times],
                                 time_to_index, dates, use_pre_controls)


def cell_rows(data, region, year):
    return data[(data["region"] == region) & (data["year"] == year)]


def cell_xbar(data, region, year):
    return cell_rows(data, region, year)[COVARIATES].mean().to_numpy()


class CellRegression:
    """OLS of y on [1, covariates] within one cell, leaving out covariates that are constant in the cell: the coefficients
    in full length (0 for a covariate left out) and their HC covariance in full size."""

    def __init__(self, data, region, year, hc="hc1"):
        rows = cell_rows(data, region, year)
        X, y = rows[COVARIATES].to_numpy(dtype=float), rows["y"].to_numpy(dtype=float)
        positions = [0] + [1 + j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 1]
        design = np.column_stack([np.ones(len(rows)), X])[:, positions]
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residuals = y - design @ beta
        n, k = design.shape
        inverse = np.linalg.inv(design.T @ design)
        scale = n / (n - k) if hc == "hc1" else 1.0
        V = inverse @ (design.T @ ((scale * residuals**2)[:, None] * design)) @ inverse
        self.beta = np.zeros(1 + X.shape[1])
        self.beta[positions] = beta
        self.V = np.zeros((1 + X.shape[1], 1 + X.shape[1]))
        self.V[np.ix_(positions, positions)] = V

    def at(self, x):
        return self.beta[0] + self.beta[1:] @ x


# A small deterministic panel: regions s1, s2, ... observed 2001-2006 with cell sizes that vary by region and period;
# y = region effect + period effect + treatment effect + within-cell noise


def small_panel(cohorts, n_regions=8, years=range(2001, 2007), effect=0.0, noise=0.0, shock=None):
    rows = []
    for i in range(1, n_regions + 1):
        region = f"s{i}"
        g = cohorts.get(region)
        for k, year in enumerate(years, start=1):
            for j in range(1, 3 + (i + 2 * k) % 4 + (5 if i == 1 and k >= 4 else 0)):
                y = i + 0.5 * k**2 + noise * math.sin(37 * i + 11 * k + 3 * j)
                if g is not None and year >= g:
                    y += effect * (1 + 0.5 * (year - g))
                if shock is not None and (region, year) == shock[:2]:
                    y += shock[2]
                rows.append((region, year, y))
    return pd.DataFrame(rows, columns=["region", "year", "y"])


def run_small(data, cohorts, *, nperm=19, seed=1234, **kwargs):
    """The wide table of didint() on a small panel with the given cohorts (region: treatment year)."""
    treated = sorted(cohorts)
    return table(data, treated_regions=treated, treatment_times=[cohorts[r] for r in treated], nperm=nperm, seed=seed, **kwargs)

