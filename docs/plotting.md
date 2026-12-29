# Plotting Examples

`didint_plot()` prepares the data for parallel trends plots and event study plots, and the
method `plot()` of its result draws them with [Matplotlib](https://matplotlib.org). This page
shows each kind of plot and its options, with the `merit.csv` data of the
[Examples](examples.md) page. The formulas behind the plots are in the
[Plotting with `didint_plot()`](details.md#plotting-with-didint_plot) section.

```python
import pandas as pd

from didintpy import didint_plot

merit = pd.read_csv("https://raw.githubusercontent.com/ebjamieson97/DiDInt.jl/main/test/data/merit.csv")
treated_regions = [34, 57, 58, 59, 61, 64, 71, 72, 85, 88]
treated_times = [2000, 1998, 1993, 1997, 1999, 1996, 1991, 1998, 1997, 2000]
```

One call to `didint_plot()` prepares the data for every kind of plot:

```python
plot_data = didint_plot(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    covariates=["asian", "black", "male"],
)
```

The `plot_type` argument of `plot()` chooses the plot:

| `plot_type`      | Plot                                                                                        |
|:-----------------|:--------------------------------------------------------------------------------------------|
| `"event"`        | Event study, one panel per `ccc` option                                                      |
| `"conditional"`  | Conditional parallel trends: the outcome means by period, per `ccc` option or per treated region |
| `"conditional2"` | Conditional parallel trends: changes since the pre-treatment period, per treated region and `ccc` option |
| `"integrated"`   | Integrated parallel trends: changes since the previous period, per treated region              |
| `"integrated2"`  | Integrated parallel trends: changes since the pre-treatment period, per treated region         |

In every plot a dashed vertical line marks the first treated period, the `treated_regions`
argument selects the treated regions to show, and panels of treated regions are ordered
from the earliest treated region to the latest. The pre-treatment period of a treated region
is the period before its first treated period.

The data of each plot are in the table of the same name (`plot_data.conditional`,
`plot_data.integrated2`, and so on). To prepare only some of them, pass their names to the
`plot_type` argument of `didint_plot()`, for example
`plot_type=["event", "integrated2"]`.

When every treated region has the same treatment time (common adoption), `"conditional2"`
and `"integrated2"` are not prepared: `didint()` then compares the periods from treatment
on with all the pre-treatment periods, not with the pre-treatment period alone (see
[Estimation Under Common Adoption](details.md#estimation-under-common-adoption)), so the gaps in those two plots would not be
its estimates.

## Event Study Plots

The event study plot shows the mean of the treated regions' covariate-adjusted outcomes by
period relative to treatment, with its confidence interval, in one panel per `ccc` option.

```python
figure = plot_data.plot(plot_type="event")
```

![Event study, one panel per ccc option](figures/plotting_event.png)

A confidence interval is drawn where at least three treated regions are behind an estimate;
the estimates without one are marked by squares. The `groupmin` argument changes that
number. The `ccc` argument selects the options to show and `window` the periods:

```python
figure = plot_data.plot(plot_type="event", ccc=["none", "int"], window=(-6, 4))
```

![Event study under two ccc options, six periods before to four after treatment](figures/plotting_event_window.png)

With `treated_regions`, the means and intervals are computed for the selected regions only,
and `weights=False` weights the treated regions equally instead of by their numbers of
observations:

```python
figure = plot_data.plot(plot_type="event", ccc="region",
                        treated_regions=[57, 59, 72, 85], weights=False, groupmin=2)
```

![Event study of four treated regions, weighted equally](figures/plotting_event_regions.png)

## Conditional Parallel Trends Plots

The conditional parallel trends plots are those of the `ccc` options other than `"int"`.
`plot_type="conditional"`, the default plot, shows the covariate-adjusted mean outcome
of each region and period (the `lambda` column of `plot_data.conditional`).
`plot_type="conditional2"` shows changes in those means since the pre-treatment period.

### Outcome means, one panel per `ccc` option

By default there is one panel per `ccc` option, including `"none"` for the unadjusted
means, with a line for every region. Each treated region has its own colour and the
never-treated regions are grey.

```python
figure = plot_data.plot()
```

![Conditional parallel trends, one panel per ccc option](figures/plotting_conditional.png)

The `ccc` and `treated_regions` arguments select the options and the treated regions to show.

```python
figure = plot_data.plot(treated_regions=72)
```

![Conditional parallel trends of treated region 72](figures/plotting_conditional_one.png)

Three treated regions under two of the options:

```python
figure = plot_data.plot(ccc=["none", "region"],
                        treated_regions=[71, 58, 64])
```

![Conditional parallel trends of three treated regions under two ccc options](figures/plotting_conditional_some.png)

### Outcome means, one panel per treated region

With `facet="region"` there is one panel per treated region and `ccc` option, a row of
panels per treated region; `ccc` selects the options, here a single one. Each panel compares
the treated region with the average of its control regions. Parallel trends under that option
means that the two lines move in parallel before the dashed line.

```python
figure = plot_data.plot(facet="region", ccc="region")
```

![Conditional parallel trends, one panel per treated region](figures/plotting_conditional_region.png)

The average weights the control regions by their numbers of observations; `weights=False`
weights them equally. `controls="separate"` draws a line for each control region instead
of their average:

```python
figure = plot_data.plot(facet="region", ccc="region", controls="separate",
                        treated_regions=[71, 58])
```

![Conditional parallel trends of two treated regions with each control region](figures/plotting_conditional_region_separate.png)

`ncols` sets the number of columns of panels, here for three selected regions:

```python
figure = plot_data.plot(facet="region", ccc="hom", weights=False,
                        treated_regions=[71, 64, 72], ncols=1, size=(6.4, 7.8))
```

![Conditional parallel trends of three treated regions in one column](figures/plotting_conditional_region_column.png)

With several `ccc` options (or without `ccc`, which shows them all), each treated region has
a row of panels, one per option:

```python
figure = plot_data.plot(facet="region", ccc=["hom", "region", "add"],
                        treated_regions=[71, 72])
```

![Conditional parallel trends of two treated regions under three ccc options](figures/plotting_conditional_region_ccc.png)

### Changes since the pre-treatment period

`didint()` compares the change in a treated region's adjusted mean outcome since its
pre-treatment period with the average change of its control regions over the same periods.
`plot_type="conditional2"` draws exactly those changes, one panel per treated region and
`ccc` option. Both lines are zero in the pre-treatment period. Here under a single option:

```python
figure = plot_data.plot(plot_type="conditional2", ccc="region")
```

![Conditional parallel trends as changes since the pre-treatment period](figures/plotting_conditional2.png)

- In a treated period, the gap between the two lines is the ATT that `didint()` estimates
  for that region and period.
- Before treatment, the gap is a placebo estimate: the same comparison where no effect is
  expected yet. Gaps close to zero support parallel trends. Gaps that drift
  steadily towards or away from zero as treatment approaches suggest that the treated
  region was on a different trend, and a jump just before treatment suggests anticipation.

Without `ccc`, every option is shown, with a row of panels per treated region and a column
per option. For one treated region this compares the options side by side:

```python
figure = plot_data.plot(plot_type="conditional2", treated_regions=72)
```

![Changes since the pre-treatment period of treated region 72 under each ccc option](figures/plotting_conditional2_ccc.png)

`controls="separate"` draws each control region, here for one treated region:

```python
figure = plot_data.plot(plot_type="conditional2", ccc="region",
                        controls="separate", treated_regions=72)
```

![Changes since the pre-treatment period of treated region 72 and of each of its control regions](figures/plotting_conditional2_separate.png)

### Not-yet-treated regions as controls

The control regions of a treated region are the never-treated regions. Calling
`didint_plot()` with `notyet=True` adds the regions of later cohorts while they are not
yet treated, as `didint()` does with the same argument. A not-yet-treated region is a
control up to the period before its own treatment.

```python
plot_notyet = didint_plot(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    covariates=["asian", "black", "male"],
    notyet=True,
)
```

```python
figure = plot_notyet.plot(plot_type="conditional2", ccc="region",
                        controls="separate", treated_regions=[71, 64])
```

![Changes since the pre-treatment period with not-yet-treated control regions](figures/plotting_conditional_notyet.png)

## Integrated Parallel Trends Plots

The integrated parallel trends plots are those of `ccc="int"`. There is one panel per
treated region, in which every region's outcome is predicted at the treated region's
covariate means.

### Changes since the previous period

`plot_type="integrated"` draws the plot of Karim & Webb (2026): the change in the
treated region's predicted outcome since the previous period (the `delta` column of
`plot_data.integrated`) next to the average change of its control regions. If the two lines
stay close to each other in the periods before the dashed line, integrated parallel trends
is plausible for that region. Under staggered adoption, the gap between them in the period at
the dashed line is the ATT that `didint()` estimates for that region's first treated period.

```python
figure = plot_data.plot(plot_type="integrated")
```

![Integrated parallel trends, changes since the previous period](figures/plotting_integrated.png)

As for the conditional plots, `weights=False` weights the control regions equally,
`controls="separate"` draws each control region, and `notyet=True` in `didint_plot()`
adds the not-yet-treated regions to the controls:

```python
figure = plot_data.plot(plot_type="integrated", controls="separate",
                        treated_regions=[71, 58])
```

![Integrated parallel trends of two treated regions with each control region](figures/plotting_integrated_separate.png)

### Changes since the pre-treatment period

`plot_type="integrated2"` draws a similar comparison, but with every change measured from the
pre-treatment period of the treated region (as opposed to just measuring the change from the prior period), as `didint()` measures it. Both lines are zero
in that period.

```python
figure = plot_data.plot(plot_type="integrated2")
```

![Integrated parallel trends, changes since the pre-treatment period](figures/plotting_integrated2.png)

As in `"conditional2"`, the gap between the two lines is the ATT that `didint()`
estimates in a treated period, and a placebo estimate before treatment. The data behind this plot
are in `plot_data.integrated2`:

```python
plot_data.integrated2.head(4)
```

```text
  region  time  period     delta    n treated_region_covars  base_period  treat_period
0     34  1989       0  0.019144  324                    34           10            11
1     11  1989       0  0.223085   84                    34           10            11
2     12  1989       0  0.062766   65                    34           10            11
3     13  1989       0  0.091315   60                    34           10            11
```

## Saving and Customising a Plot

`plot()` returns a Matplotlib `Figure`, which can be saved with its method `savefig()` or
modified like any other Matplotlib figure; `matplotlib.pyplot.show()` displays it. The
`title`, `size` (in inches) and `ncols` arguments change its appearance (`title=""` leaves the
title out), and `theme` takes a dict of Matplotlib settings (rcParams) that replaces the
default look.

```python
figure = plot_data.plot(plot_type="integrated2", treated_regions=[72, 57],
                        title="Merit aid and college attendance", size=(7.6, 4.2))
```

![An integrated parallel trends plot with a title and size of its own](figures/plotting_custom.png)

```py
figure.savefig("trends.png", dpi=200)
```
