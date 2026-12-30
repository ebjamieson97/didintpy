# didintpy

Integrated difference-in-differences!

**didintpy** introduces two functions:

- `didint()`, which is used for estimating the average effect of treatment on the treated (ATT) while accounting for various
  violations of the common causal covariates (CCC) assumption
- `didint_plot()`, which prepares and draws parallel trends plots that help determine which CCC violation should be accounted
  for when using `didint()`, as well as event study plots. The plots are drawn with [Matplotlib](https://matplotlib.org); the
  data behind them are returned as well, for use with any other plotting package.

To learn more about the common causal covariates assumption and integrated difference-in-differences please see
[Karim & Webb (2026)](https://arxiv.org/abs/2412.14447).

This is the native Python version of the Julia package [DiDInt.jl](https://github.com/ebjamieson97/DiDInt.jl): it has the same
arguments, options and output, and does not need Julia.

## Installation

```
pip install "didintpy[plot]"
```

The `plot` extra installs Matplotlib, which is only needed to draw the plots; `pip install didintpy` leaves it out. The package
needs Python 3.10 or later, NumPy, SciPy and pandas.

## `didint()` - Estimate ATT

The function `didint()` estimates the ATT while adjusting for covariates that may vary by region, time, or both. It works for
both staggered and common adoption, and reports heteroskedasticity-robust and jackknife standard errors along with
randomization inference p-values. Under common adoption (every treated region treated at the same time) the ATT comes from a
single regression of the first-stage estimates on region effects, period effects and a treatment indicator, as in
[UN-DID](https://arxiv.org/abs/2403.15910), and only the aggregate ATT (or the ATT of each policy) is reported.

The example uses individual-level data on college attendance in U.S. states, ten of which adopted a merit scholarship between
1991 and 2000. A state is a region here, so the `state` column is passed as the `region` argument.

```python
import pandas as pd

from didintpy import coef, didint, didint_plot

# Define treated regions and their respective treatment times
treated_regions = [34, 57, 58, 59, 61, 64, 71, 72, 85, 88]
treated_times = [2000, 1998, 1993, 1997, 1999, 1996, 1991, 1998, 1997, 2000]

# Load the data
merit = pd.read_csv("https://raw.githubusercontent.com/ebjamieson97/DiDInt.jl/main/test/data/merit.csv")

# Run the DID-INT model
result = didint(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    seed=1234,
    ccc="region",
    covariates=["male", "asian", "black"],
    agg="cohort",
    nperm=399,
)
result
```

```text
DID-INT results
  Outcome:          coll
  Model:            Region-Varying DID-INT (ccc = "region")
  Covariates:       male, asian, black
  Aggregation:      "cohort" (by treatment time)
  Weighting:        "both"
  Controls:         never-treated regions
  Periods:          1 year, from 1989 to 2000
  Standard errors:  HC1 (se) and jackknife (jknife_se)
  Permutations:     399 (seed 1234)

Aggregate ATT
 estimate       att        se          pval         jknife_se  jknife_pval  ri_pval
------------------------------------------------------------------------------------
 Aggregate ATT  0.0462414  0.00769881  0.000959237  0.0123516   0.00046902     0.13

Sub-aggregate ATTs by treatment time (7)
 treatment_time  att          se          pval       jknife_se        jknife_pval      ri_pval  weight
----------------------------------------------------------------------------------------------------------
 1991-01-01       0.0553354   0.0222024   0.0342914  missing          missing           0.42    0.201796
 1993-01-01       0.0504489   0.0161905   0.0169391  missing          missing           0.4675  0.191535
 1996-01-01       0.0424116   0.0255707   0.172536   missing          missing           0.5675  0.0756734
 1997-01-01       0.0606879   0.0236147   0.037012         0.0328756        0.0708186   0.29    0.321077
 1998-01-01       0.0398137   0.0406649   0.372511         0.0813398        0.626647    0.5425  0.108593
 1999-01-01       0.00173622  0.00350574  0.707256   missing          missing           0.99    0.0354853
 2000-01-01      -0.0253317   0.0333203   0.586179         0.0971445        0.795346    0.7675  0.0658401
```

`didint()` returns a `DiDIntResult`, which prints the summary shown above. The estimates are stored as tables:

- `result.agg`: the aggregate ATT with its standard errors and p-values
- `result.sub`: the sub-aggregate ATTs
- `result.att_rt`: the ATT of each treated region in each period

They are also available as pandas Series with `coef()` and `stderror()`, for example the seven cohort ATTs:

```python
coef(result, level="sub")
```

```text
0    0.055335
1    0.050449
2    0.042412
3    0.060688
4    0.039814
5    0.001736
6   -0.025332
Name: att, dtype: Float64
```

`result.to_dataframe()` collects everything in one wide table.

Other aggregations are available through the `agg` argument (`"cohort"`, `"simple"`, `"region"`, `"rgt"`, `"time"`,
`"calendar"`), as are separate ATTs by policy when treated regions adopt different policies (`"policy"`, `"policy_gt"`,
`"policy_cohort"`, `"policy_calendar"`, `"policy_time"`). `help(didint)` describes every argument.

## `didint_plot()` - Parallel Trends and Event Study Plots

The `didint_plot()` function prepares the data for parallel trends plots and event study plots. It returns a `DiDIntPlot`,
which holds a table for each kind of plot and draws them with its method `plot()`.

```python
# Prepare the data for every kind of plot
plot_data = didint_plot(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    covariates=["asian", "black", "male"],
)
plot_data
```

```text
DID-INT plot data
  Outcome:          coll
  Covariates:       asian, black, male
  ccc options:      none, hom, time, region, add, int
  Treated regions:  34 (2000), 57 (1998), 58 (1993), 59 (1997), 61 (1999), 64 (1996),
                    71 (1991), 72 (1998), 85 (1997), 88 (2000)
  Controls:         never-treated regions
  Periods:          1 year, from 1989 to 2000

Tables of plot data, each drawn with .plot(plot_type=...) (see help(DiDIntPlot))
  event          126 rows: ccc, time_since_treatment, y, se, ci_lower, ci_upper, ngroup
  conditional    3060 rows: region, time, period, ccc, lambda, n
  conditional2   23100 rows: region, time, period, ccc, delta, n, treated_region, base_period, treat_period
  integrated     4620 rows: region, time, period, delta, n, treated_region_covars, treat_period
  integrated2    4620 rows: region, time, period, delta, n, treated_region_covars, base_period, treat_period
```

For example, the table of the conditional parallel trends has the covariate-adjusted mean outcome (`lambda`) of every region
and period, for every `ccc` option except `"int"`:

```python
plot_data.conditional.head(4)
```

```text
  region  time  period  ccc    lambda   n
0     11  1989       0  hom  0.467895  39
1     11  1990       1  hom  0.316912  35
2     11  1991       2  hom  0.445936  33
3     11  1992       3  hom  0.579997  32
```

The `conditional2` and `integrated2` tables hold the same comparisons as `conditional` and `integrated`, as changes since the
period before each treated region's treatment (they are not prepared under common adoption, where `didint()` compares with all
the pre-treatment periods). The `plot_type` argument of `didint_plot()` selects the kinds of plot data to prepare, for example
`plot_type=["event", "integrated2"]`.

## Plots

The `plot_type` argument of `plot()` chooses the plot, and `plot()` returns a Matplotlib figure. One of each:

```python
# Event study: the mean of the treated regions by period relative to treatment
figure = plot_data.plot(plot_type="event")
```

![Event study plot](https://raw.githubusercontent.com/ebjamieson97/didintpy/main/docs/figures/readme_event.png)

```python
# Conditional parallel trends: the covariate-adjusted mean outcome of every region, under each ccc option
figure = plot_data.plot(plot_type="conditional")
```

![Conditional parallel trends plot](https://raw.githubusercontent.com/ebjamieson97/didintpy/main/docs/figures/readme_conditional.png)

```python
# Conditional parallel trends as changes since the pre-treatment period, here for treated region 72
# under each ccc option: the gap between the lines is the ATT after treatment and a placebo estimate before
figure = plot_data.plot(plot_type="conditional2", treated_regions=72)
```

![Conditional parallel trends plot of changes since the pre-treatment period](https://raw.githubusercontent.com/ebjamieson97/didintpy/main/docs/figures/readme_conditional2.png)

```python
# Integrated parallel trends (ccc="int"): each treated region next to the average of its control
# regions, as changes since the previous period
figure = plot_data.plot(plot_type="integrated")
```

![Integrated parallel trends plot](https://raw.githubusercontent.com/ebjamieson97/didintpy/main/docs/figures/readme_integrated.png)

```python
# Integrated parallel trends as changes since the pre-treatment period
figure = plot_data.plot(plot_type="integrated2")
```

![Integrated parallel trends plot of changes since the pre-treatment period](https://raw.githubusercontent.com/ebjamieson97/didintpy/main/docs/figures/readme_integrated2.png)

There are more options: selecting treated regions and `ccc` options, one panel per treated region for the conditional parallel
trends, each control region instead of their average, equal weights, and not-yet-treated regions as controls.

## Documentation

The `docs` folder of the repository has three pages: `examples.md` (staggered and common adoption, policies, a single control
region), `plotting.md` (every plot and its options) and `details.md` (the formulas and the computations). Changes between
versions are listed in `CHANGELOG.md`, also in the repository.

## Authors

Eric Jamieson and Matthew D. Webb

## Citations

- Karim & Webb (2026). ["Good Controls Gone Bad: Difference-in-Differences with Covariates".](https://arxiv.org/abs/2412.14447)
- MacKinnon & Webb (2020). ["Randomization inference for difference-in-differences with few treated clusters".](https://doi.org/10.1016/j.jeconom.2020.04.024)
