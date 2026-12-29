# Changelog

## 0.12.0

First release: the native Python version of version 0.12.0 of the Julia package
[DiDInt.jl](https://github.com/ebjamieson97/DiDInt.jl), with the same estimators, arguments, output columns and messages.

- `didint()` estimates the ATT under staggered or common adoption, with covariates whose effects may vary by region, by time,
  or by both, and reports heteroskedasticity-robust and jackknife standard errors and randomization inference p-values.
- `didint_plot()` prepares the data for parallel trends and event study plots, and the `plot()` method of its result draws them
  with Matplotlib.
