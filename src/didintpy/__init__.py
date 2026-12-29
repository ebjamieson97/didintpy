"""Integrated difference-in-differences.

The package has two main functions:

- `didint` estimates the average effect of treatment on the treated (ATT) while accounting for covariates whose
  effects may vary by region, by time, or by both. It returns a `DiDIntResult`.
- `didint_plot` prepares the data for parallel trends and event study plots, as a `DiDIntPlot`, whose method
  `plot` draws them with Matplotlib.

The estimator is that of Karim & Webb (2026), "Good Controls Gone Bad: Difference-in-Differences with Covariates",
https://arxiv.org/abs/2412.14447. This is the native Python version of the Julia package DiDInt.jl.
"""

from ._messages import DiDIntError, DiDIntWarning
from .didint_plot import didint_plot
from .estimate_didint import didint
from .plots import DiDIntPlot
from .results import DiDIntResult, coef, coefnames, stderror

__version__ = "0.12.0"

__all__ = ["DiDIntError", "DiDIntPlot", "DiDIntResult", "DiDIntWarning", "coef", "coefnames", "didint", "didint_plot",
           "stderror"]
