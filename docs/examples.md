# Examples

The examples below use the `merit.csv` dataset of the Julia package [DiDInt.jl](https://github.com/ebjamieson97/DiDInt.jl). It
contains individual-level survey data on college attendance (`coll`), state identifiers (`state`), survey year (`year`), and
demographic covariates (`male`, `asian`, `black`). The dataset covers U.S. states over the period 1989-2000 and is used to
study the effect of merit scholarships on college attendance. Each state is a region in the terminology of **didintpy**, so the
`state` column is passed as the `region` argument.

```python
import pandas as pd

from didintpy import coef, coefnames, didint, didint_plot, stderror

merit = pd.read_csv("https://raw.githubusercontent.com/ebjamieson97/DiDInt.jl/main/test/data/merit.csv")
merit.head()
```

```text
   coll  merit  male  black  asian  year  state  chst     styr       eta     alpha  stch  stchid   ind  stnchid  stid
0   0.0    0.0   1.0    0.0    0.0  1993     11   0.0  12993.0 -0.383748  0.033746   0.0     NaN  52.0     11.0   1.0
1   1.0    0.0   1.0    0.0    0.0  1997     11   0.0  12997.0  0.627288  0.033746   0.0     NaN  52.0     11.0   1.0
2   1.0    0.0   0.0    0.0    0.0  1992     11   0.0  12992.0  0.547032  0.033746   0.0     NaN  52.0     11.0   1.0
3   0.0    0.0   1.0    0.0    0.0  1989     11   0.0  12989.0 -0.363045  0.033746   0.0     NaN  52.0     11.0   1.0
4   0.0    0.0   1.0    0.0    0.0  1991     11   0.0  12991.0 -0.372118  0.033746   0.0     NaN  52.0     11.0   1.0
```

## Staggered Adoption

This example illustrates a staggered adoption setting in which ten regions adopted merit-aid programmes at different points
between 1991 and 2000.

### Running `didint()`

```python
treated_regions = [34, 57, 58, 59, 61, 64, 71, 72, 85, 88]
treated_times = [2000, 1998, 1993, 1997, 1999, 1996, 1991, 1998, 1997, 2000]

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

`didint()` returns a `DiDIntResult`. Displaying it, as above, prints a summary of the specification, the aggregate ATT, and the
sub-aggregate ATTs (here, one per treatment time). Jackknife standard errors are missing for cohorts with a single treated
region (see the [Jackknife](details.md#jackknife) section).

### Working with the results

The estimates are stored as tables in the attributes of the result. The aggregate ATT with its standard errors and p-values:

```python
result.agg
```

```text
        estimate       att        se      pval  jknife_se  jknife_pval  ri_pval
0  Aggregate ATT  0.046241  0.007699  0.000959   0.012352     0.000469     0.13
```

The sub-aggregate ATTs, with the weight of each in the aggregate ATT:

```python
result.sub
```

```text
  treatment_time       att        se      pval  jknife_se  jknife_pval  ri_pval    weight
0     1991-01-01  0.055335  0.022202  0.034291       <NA>         <NA>     0.42  0.201796
1     1993-01-01  0.050449   0.01619  0.016939       <NA>         <NA>   0.4675  0.191535
2     1996-01-01  0.042412  0.025571  0.172536       <NA>         <NA>   0.5675  0.075673
3     1997-01-01  0.060688  0.023615  0.037012   0.032876     0.070819     0.29  0.321077
4     1998-01-01  0.039814  0.040665  0.372511    0.08134     0.626647   0.5425  0.108593
5     1999-01-01  0.001736  0.003506  0.707256       <NA>         <NA>     0.99  0.035485
6     2000-01-01 -0.025332   0.03332  0.586179   0.097144     0.795346   0.7675   0.06584
```

The ATT for each treated region in each period from its treatment time on, which is what every other estimate is computed from:

```python
result.att_rt.head()
```

```text
  region       gvar          t         g1  periods_post_treat       att        se      pval  n_t    n  n_controls
0     34 2000-01-01 2000-01-01 1999-01-01                   0 -0.045534  0.016893   0.01023  127  257          41
1     57 1998-01-01 1998-01-01 1997-01-01                   0   0.05575  0.017299  0.002527   37   72          41
2     57 1998-01-01 1999-01-01 1997-01-01                   1 -0.045368   0.01703  0.011074   34   69          41
3     57 1998-01-01 2000-01-01 1997-01-01                   2  -0.13436  0.013642       0.0   25   60          41
4     58 1993-01-01 1993-01-01 1992-01-01                   0  0.031118  0.015669  0.053924   58  103          41
```

The estimates and standard errors are also available as pandas Series, with the functions `coef()`, `stderror()` and
`coefnames()` or the methods of the same names:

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

```python
stderror(result, level="sub", type="jackknife")
```

```text
0        <NA>
1        <NA>
2        <NA>
3    0.032876
4     0.08134
5        <NA>
6    0.097144
Name: jknife_se, dtype: Float64
```

```python
coefnames(result, level="sub")
```

```text
['1991-01-01', '1993-01-01', '1996-01-01', '1997-01-01', '1998-01-01', '1999-01-01', '2000-01-01']
```

In every table a value that was not computed is missing (`pandas.NA`), whereas `NaN` is a value that was computed and is not
defined, for example an HC3 standard error with a leverage of one. `isna()` is only true for the first.

Finally, every result can be collected in a single wide table with `result.to_dataframe()`, which can be written to a file, for
example with `result.to_dataframe().to_csv("results.csv", index=False)`:

```python
list(result.to_dataframe().columns)
```

```text
['treatment_time', 'att_cohort', 'agg_att', 'se_agg_att', 'pval_agg_att', 'jknifese_agg_att', 'jknifepval_agg_att', 'ri_pval_agg_att', 'nperm', 'se_att_cohort', 'pval_att_cohort', 'jknifese_att_cohort', 'jknifepval_att_cohort', 'ri_pval_att_cohort', 'weights', 'adoption', 'period', 'start_date', 'end_date']
```

### Other aggregations

The `agg` argument controls how the ATTs for each treated region and period are grouped into sub-aggregate ATTs (see the
[Aggregation](details.md#aggregation) section). For example, `agg="time"` groups them by the number of periods since treatment:

```python
result_time = didint(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    seed=1234,
    ccc="region",
    covariates=["male", "asian", "black"],
    agg="time",
    nperm=399,
)
result_time.sub
```

```text
   periods_post_treat       att        se      pval  jknife_se  jknife_pval  ri_pval    weight
0                 0.0  0.037051  0.027623  0.212682   0.032719     0.262863    0.265  0.259513
1                 1.0  0.021587  0.019073  0.294996    0.02316     0.355784   0.5625  0.200513
2                 2.0  0.047384  0.023734  0.092877   0.026661     0.081609    0.215  0.178281
3                 3.0  0.070809  0.029034  0.071299   0.041861     0.096959     0.19  0.138948
4                 4.0  0.102901  0.036379  0.105561    0.04824     0.037846   0.1075     0.059
5                 5.0  0.110873  0.004481  0.025713   0.016094          0.0     0.18  0.047456
6                 6.0  0.061653  0.021368  0.212393   0.034548     0.080401   0.4425  0.041898
7                 7.0  0.014414  0.075829  0.880416   0.114065      0.89995    0.855  0.037623
8                 8.0 -0.073354  0.015486  0.000027       <NA>         <NA>    0.445  0.017529
9                 9.0  0.043603  0.016952  0.013926       <NA>         <NA>   0.6575  0.019239
```

### Running `didint_plot()`

`didint_plot()` prepares the data for parallel trends plots and event study plots, and returns them as a `DiDIntPlot`. One call
prepares the data for every kind of plot:

```python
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

`plot_data.plot(plot_type=...)` draws each of these: the [Plotting Examples](plotting.md) page shows every plot, and the
[Plotting with `didint_plot()`](details.md#plotting-with-didint_plot) section gives the formulas behind them. The data of each
kind of plot are in the table of the same name. The `plot_type` argument of `didint_plot()` selects the kinds to prepare, and
`ccc` the options.

#### Conditional parallel trends data

The `conditional` table has the mean outcome of each region and period, residualised by the covariates as each `ccc` option
other than `"int"` specifies (`lambda`), and the number of observations behind it (`n`). `"none"` is the option without
covariates.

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

How the series of a treated region changes over time relative to the series of its controls is exactly the comparison that
`didint()` bases its estimates on under these options. The *level* of a series rests on a convention (the adjusted means are
evaluated at covariates equal to zero), but another choice of covariate values would shift the series together and leave their
parallelism unaffected.

The `conditional2` table has those changes themselves: for each treated region (`treated_region`), the change in `lambda` of
that region and of each of its control regions (`region`) since the period before its treatment (`base_period`).

```python
plot_data.conditional2.head(4)
```

```text
  region  time  period  ccc     delta    n treated_region  base_period  treat_period
0     34  1989       0  hom  0.020924  324             34           10            11
1     11  1989       0  hom  0.236957   84             34           10            11
2     12  1989       0  hom  0.092424   65             34           10            11
3     13  1989       0  hom  0.040390   60             34           10            11
```

#### Integrated parallel trends data

Under `ccc="int"` another choice of covariate values would change each point of a series by its own amount, so the levels cannot
be compared. The `integrated` table therefore has, for each treated region (`treated_region_covars`), the change in the
predicted outcome since the previous period (`delta`) of that region and of each of its control regions (`region`), with every
region evaluated at the covariate means of `treated_region_covars`. `treat_period` is the period in which that treated region is
first treated, and `n` the number of observations of `region` in the two periods.

```python
plot_data.integrated.head(4)
```

```text
  region  time  period     delta    n treated_region_covars  treat_period
0     34  1990       1 -0.079152  375                    34            11
1     11  1990       1 -0.125941   74                    34            11
2     12  1990       1  0.022310   72                    34            11
3     13  1990       1 -0.160495   64                    34            11
```

The `integrated2` table has the same changes measured from the period before the treated region's treatment (`base_period`). In
both tables the control regions are the never-treated regions; `notyet=True` adds the regions of later cohorts while they are
not yet treated.

#### Event study data

The `event` table has the treated-region means by period relative to treatment, with standard errors and confidence interval
bounds.

```python
plot_data.event.head(4)
```

```text
   ccc  time_since_treatment         y        se  ci_lower  ci_upper  ngroup
0  add                   -11  0.517280  0.104552  -0.81118   1.84574       2
1  add                   -10  0.439195  0.054964  0.202703  0.675687       3
2  add                    -9  0.472126  0.028976  0.391675  0.552577       5
3  add                    -8  0.438300  0.030128  0.364579   0.51202       7
```

The `ccc` column indicates which model was used (`"hom"`, `"time"`, `"region"`, `"add"`, `"int"`, or `"none"` for no
covariates), and `time_since_treatment == 0` marks the treatment period; negative values are pre-treatment and positive values
are post-treatment.

## Separate ATTs by Policy

When treated regions adopt different policies, the policy aggregation options report an ATT for each policy. The merit data does
not record different types of merit-aid programmes, so purely for illustration the ten treated regions are split here into two
made-up policy types, `"A"` and `"B"`, using the `treated_policies` argument (the `pvar` argument can be used instead when the
policy is stored in a column of the data).

```python
treated_policies = ["A", "A", "B", "A", "B", "A", "B", "B", "A", "B"]

result_policy = didint(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    treated_policies=treated_policies,
    seed=1234,
    ccc="region",
    covariates=["male", "asian", "black"],
    agg="policy",
    combine_policies=True,
    nperm=399,
)
result_policy
```

```text
DID-INT results
  Outcome:          coll
  Model:            Region-Varying DID-INT (ccc = "region")
  Covariates:       male, asian, black
  Aggregation:      "policy" (by policy)
  Weighting:        "both"
  Controls:         never-treated regions
  Periods:          1 year, from 1989 to 2000
  Standard errors:  HC1 (se) and jackknife (jknife_se)
  Permutations:     399 (seed 1234)

Pooled ATT and ATT by policy
 estimate    att        se          pval         jknife_se  jknife_pval  ri_pval  policy_weight
------------------------------------------------------------------------------------------------
 Pooled ATT  0.0461228  0.00749389  0.10254      0.0178092   0.0125462    0.135       missing
 Policy A    0.0386289  0.0198199   0.0690503    0.0337412   0.257718     0.3225            0.5
 Policy B    0.0536167  0.0124119   0.000253747  0.0102837   3.53862e-6   0.205             0.5
```

Setting `combine_policies=True` also reports the pooled ATT across policies, here weighting the two policies equally (the
`policy_weight` column). See the [Policies](details.md#policies) section for the other policy aggregation options and for the
weighting of policies in the pooled ATT.

### Cohort ATTs With and Without Policies

`agg="cohort"` reports one ATT per treatment time and ignores the policies, whereas `agg="policy_cohort"` reports one ATT per
treatment time *within each policy*. With the made-up policies above, the two treated regions of the 1998 cohort have different
policies, as do the two treated regions of the 2000 cohort; the two regions of the 1997 cohort both have policy `"A"`, and every
other cohort consists of a single region.

Under `agg="cohort"` there are seven cohort ATTs, whether or not policies are given:

```python
result_cohort = didint(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    treated_policies=treated_policies,
    seed=1234,
    ccc="region",
    covariates=["male", "asian", "black"],
    agg="cohort",
    nperm=399,
)
result_cohort.sub[["treatment_time", "att", "se", "jknife_se", "weight"]]
```

```text
  treatment_time       att        se  jknife_se    weight
0     1991-01-01  0.055335  0.022202       <NA>  0.201796
1     1993-01-01  0.050449   0.01619       <NA>  0.191535
2     1996-01-01  0.042412  0.025571       <NA>  0.075673
3     1997-01-01  0.060688  0.023615   0.032876  0.321077
4     1998-01-01  0.039814  0.040665    0.08134  0.108593
5     1999-01-01  0.001736  0.003506       <NA>  0.035485
6     2000-01-01 -0.025332   0.03332   0.097144   0.06584
```

Under `agg="policy_cohort"` the cohorts are formed within each policy:

```python
result_policy_cohort = didint(
    "coll", "state", "year", merit,
    treatment_times=treated_times,
    treated_regions=treated_regions,
    treated_policies=treated_policies,
    seed=1234,
    ccc="region",
    covariates=["male", "asian", "black"],
    agg="policy_cohort",
    nperm=399,
)
result_policy_cohort
```

```text
DID-INT results
  Outcome:          coll
  Model:            Region-Varying DID-INT (ccc = "region")
  Covariates:       male, asian, black
  Aggregation:      "policy_cohort" (by policy and treatment time)
  Weighting:        "both"
  Controls:         never-treated regions
  Periods:          1 year, from 1989 to 2000
  Standard errors:  HC1 (se) and jackknife (jknife_se)
  Permutations:     399 (seed 1234)

ATT by policy
 estimate  att        se          pval         jknife_se  jknife_pval  ri_pval
-------------------------------------------------------------------------------
 Policy A  0.0386289  0.0208515   0.161013     0.0337412   0.257718     0.3225
 Policy B  0.0536167  0.00606071  0.000901416  0.0102837   3.53862e-6   0.205

Sub-aggregate ATTs by policy and treatment time (9)
 policy  treatment_time  att          se          pval         jknife_se        jknife_pval      ri_pval  weight
--------------------------------------------------------------------------------------------------------------------
 A       1996-01-01       0.0424116   0.0255707   0.172536     missing          missing           0.615   0.153779
 A       1997-01-01       0.0606879   0.0236147   0.037012           0.0328756        0.0708186   0.2325  0.652476
 A       1998-01-01      -0.0295705   0.0527826   0.631703     missing          missing           0.8475  0.0834057
 A       2000-01-01      -0.0455338   0.0168927   0.0102302    missing          missing           0.695   0.110339
 B       1991-01-01       0.0553354   0.0222024   0.0342914    missing          missing           0.45    0.397306
 B       1993-01-01       0.0504489   0.0161905   0.0169391    missing          missing           0.48    0.377104
 B       1998-01-01       0.0819712   0.0533283   0.264087     missing          missing           0.275   0.132997
 B       1999-01-01       0.00173622  0.00350574  0.707256     missing          missing           0.99    0.0698653
 B       2000-01-01       0.0696929   0.0168927   0.000181788  missing          missing           0.6025  0.0227273
```

Comparing the two sets of results:

- The 1998 and 2000 cohorts, which contain both policies, are each split in two: one ATT for the region with policy `"A"` and
  one for the region with policy `"B"`. Each of these is now based on a single treated region, so it has no jackknife standard
  error. The split can matter: the 2000 cohort has an ATT of about -0.025 as a whole, which is made up of about -0.046 under
  policy `"A"` and 0.070 under policy `"B"`.
- The cohorts that contain a single policy (1991, 1993, 1996, 1997 and 1999) appear once, under that policy, with the same ATT
  and standard errors as under `agg="cohort"`. Their randomization inference p-values differ slightly, because for the policy
  aggregation options a region's policy is reassigned together with its treatment time.
- The `weight` column now gives the weight of each cohort ATT *within its policy*, and the ATT of each policy (the first table
  of the output) is the weighted mean of the cohort ATTs of that policy. There is no single aggregate ATT; setting
  `combine_policies=True` adds the pooled ATT across policies, as in the example above.

## The Aggregate ATT Across Aggregation Options

With the default weighting (`weighting="both"`), and also with `weighting="att"`, the aggregate ATT does not depend on the `agg`
option (see the [Aggregate ATT Equivalency](details.md#aggregate-att-equivalency) section). Running the staggered adoption
example above with every (non-policy) `agg` option and the default weighting:

```python
aggs = ["cohort", "simple", "region", "rgt", "time", "calendar"]

results = [
    didint(
        "coll", "state", "year", merit,
        treatment_times=treated_times,
        treated_regions=treated_regions,
        seed=1234,
        ccc="region",
        covariates=["male", "asian", "black"],
        agg=agg,
        nperm=399,
    )
    for agg in aggs
]

# The aggregate ATT and its inference, one row per agg option
pd.concat([r.agg for r in results], keys=aggs, names=["agg", None]).droplevel(1)
```

```text
               estimate       att        se      pval  jknife_se  jknife_pval  ri_pval
agg
cohort    Aggregate ATT  0.046241  0.007699  0.000959   0.012352     0.000469     0.13
simple    Aggregate ATT  0.046241  0.010071  0.000065   0.012352     0.000469     0.13
region    Aggregate ATT  0.046241  0.009552   0.00092   0.012352     0.000469   0.1675
rgt       Aggregate ATT  0.046241  0.011431  0.000232   0.012352     0.000469   0.1675
time      Aggregate ATT  0.046241  0.008734  0.000497   0.012352     0.000469     0.13
calendar  Aggregate ATT  0.046241  0.007184   0.00012   0.012352     0.000469     0.13
```

The aggregate ATT (`att`) is identical in every row. Its HC standard error and p-value (`se`, `pval`) differ, as they are
computed from the spread of the sub-aggregate ATTs of each option. The jackknife standard error and p-value do not differ: each
removal of a region recomputes the same aggregate ATT, whatever the grouping. Neither does the randomization inference p-value,
except under `"region"` and `"rgt"`, whose randomization inference draws an additional stand-in region for each treated region
(see the [Randomization Inference](details.md#randomization-inference) section).

## Common Adoption

When every treated region is treated at the same time, `didint()` is called in the same way, but the ATT comes from a single
regression of the first-stage estimates on region effects, period effects and a treatment indicator, which compares the periods
from treatment on with all the pre-treatment periods (see
[Estimation Under Common Adoption](details.md#estimation-under-common-adoption)). The result is the aggregate ATT alone: there
are no sub-aggregate ATTs, and the `agg` argument is ignored unless it is a policy aggregation, which gives an ATT for each
policy. This example keeps the two regions that adopted merit-aid programmes in 1998 along with the never-treated regions. A
single treatment time applies to every treated region.

```python
merit_common = merit[merit["state"].isin([57, 72]) | ~merit["state"].isin(treated_regions)]

result_common = didint(
    "coll", "state", "year", merit_common,
    treated_regions=[57, 72],
    treatment_times=1998,
    seed=1234,
    ccc="hom",
    covariates=["male", "asian", "black"],
    nperm=399,
)
result_common
```

```text
DID-INT results
  Outcome:          coll
  Model:            Homogeneous DID-INT (ccc = "hom")
  Covariates:       male, asian, black
  Adoption:         common (one regression on region and period effects)
  Weighting:        "both"
  Controls:         never-treated regions
  Periods:          1 year, from 1989 to 2000
  Standard errors:  HC1 (se) and jackknife (jknife_se)
  Permutations:     399 (seed 1234)

Aggregate ATT
 estimate       att        se        pval      jknife_se  jknife_pval  ri_pval
-------------------------------------------------------------------------------
 Aggregate ATT  0.0428321  0.033999  0.208377  0.0311221     0.176035    0.315
```

The `sub` and `att_rt` tables of the result are empty, and `result_common.specs.adoption` is `"common"`.

### Trying a different CCC assumption

The `ccc` argument controls the assumption made about how covariate effects vary across regions and time. Swapping `ccc="hom"`
for any of `"time"`, `"region"`, `"add"`, or `"int"` changes whether covariate effects are allowed to vary by time, by region,
additively by both, or interactively by both, respectively. For example:

```python
result_common_int = didint(
    "coll", "state", "year", merit_common,
    treated_regions=[57, 72],
    treatment_times=1998,
    seed=1234,
    ccc="int",
    covariates=["male", "asian", "black"],
    nperm=399,
)
result_common_int.agg
```

```text
        estimate       att        se      pval  jknife_se  jknife_pval  ri_pval
0  Aggregate ATT  0.043049  0.031351  0.170383   0.036075     0.239449   0.3075
```

## A Single Control Region

This example compares two treated regions (region `71`, treated in 1991, and region `58`, treated in 1993) against a single
untreated control region (region `73`). With `agg="rgt"`, an ATT is reported for each treated region in each period from its
treatment time onwards. With only one control region, the usual standard error of each of these ATTs cannot be computed; setting
`edgecase=True` recovers it from the first-stage estimates instead.

```python
merit_trio = merit[merit["state"].isin([58, 71, 73])]

result_trio = didint(
    "coll", "state", "year", merit_trio,
    treated_regions=[71, 58],
    treatment_times=[1991, 1993],
    seed=1234,
    ccc="hom",
    covariates=["male", "asian", "black"],
    agg="rgt",
    edgecase=True,
)
result_trio.sub[["region", "t", "att", "se"]]
```

```text
   region          t       att        se
0      58 1993-01-01  0.173457  0.141334
1      58 1994-01-01  0.149967   0.13993
2      58 1995-01-01  0.152525   0.14233
3      58 1996-01-01   0.14048  0.141403
4      58 1997-01-01  0.316995  0.139432
5      58 1998-01-01  0.331094   0.14596
6      58 1999-01-01  0.266865  0.139737
7      58 2000-01-01 -0.001744  0.143051
8      71 1991-01-01 -0.052589  0.136377
9      71 1992-01-01 -0.175693  0.133541
10     71 1993-01-01 -0.092596  0.130423
11     71 1994-01-01 -0.133946  0.134064
12     71 1995-01-01  0.055217  0.132846
13     71 1996-01-01 -0.028461  0.129006
14     71 1997-01-01  0.088656  0.132426
15     71 1998-01-01  0.107286  0.141591
16     71 1999-01-01 -0.109429  0.127851
17     71 2000-01-01 -0.142255  0.137864
```

No p-value accompanies these standard errors, as the regression behind each ATT has no residual degrees of freedom. With a
single control region there is also nothing for the jackknife to compute and only five alternative treatment assignments for the
randomization inference, so `didint()` issues warnings to that effect. For more information on these standard errors, including a
caveat for panel data, see the section
[Computation of Edge Case Standard Errors](details.md#computation-of-edge-case-standard-errors).

Under common adoption the edge case only arises with one treated region, one control region, one period before treatment and one
from treatment on: with more periods the single regression that gives the ATT has residual degrees of freedom, and `edgecase`
changes nothing.

`help(didint)` and `help(didint_plot)` describe every argument, and the [Under the Hood](details.md) page has more details.
