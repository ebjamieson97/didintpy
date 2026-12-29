"""The hand-built design of test_construct_diff_df.py: A treated in 2005, B in 2007, C and D never treated, 2003-2008,
with lambda_{r,t} = 100 r + t^2 and n_{r,t} = 2 r + t, where r and t are the positions (from 1) of region and period."""

from datetime import date

import numpy as np
import pandas as pd

from didintpy.common_computation import Cells
from didintpy.estimate_didint import construct_diff_df


def Y(year):
    return date(year, 1, 1)


REGIONS = ["A", "B", "C", "D"]
DATES = [Y(year) for year in range(2003, 2009)]


def lambda_of(region, t):
    return 100.0 * (REGIONS.index(region) + 1) + (DATES.index(t) + 1) ** 2


def n_of(region, t):
    return 2 * (REGIONS.index(region) + 1) + DATES.index(t) + 1


def lambda_index(region, t):
    return 6 * REGIONS.index(region) + DATES.index(t)


CELLS = Cells(REGIONS, DATES, np.repeat(np.arange(4), 6), np.tile(np.arange(6), 4),
              np.array([n_of(r, t) for r in REGIONS for t in DATES]), list(range(4)), list(range(6)))
LAMBDAS = pd.DataFrame({"region": np.repeat(REGIONS, 6), "time": DATES * 4,
                        "lambda": [lambda_of(r, t) for r in REGIONS for t in DATES], "lambda_index": range(24)})


def run_construct_diff_df(use_pre_controls):
    return construct_diff_df(LAMBDAS, CELLS, ["A", "B"], [Y(2005), Y(2007)], {t: i for i, t in enumerate(DATES)}, DATES,
                             use_pre_controls)
