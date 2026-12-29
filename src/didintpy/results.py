###########################################################################################
# results.py: the object that didint() returns                                            #
#                                                                                         #
#   Section 1: Columns of the tables                                                      #
#   Section 2: DiDIntResult                                                               #
#   Section 3: Building it from the table of results                                      #
#   Section 4: Display                                                                    #
###########################################################################################

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import estimate_didint as estimator
from ._messages import DiDIntError
from .common_computation import ismissing, missing
from .date_helpers import to_datetimes

###########################################################################################
# Section 1: Columns of the tables                                                        #
#                                                                                         #
# Estimates are in columns of dtype Float64, which keep a value that is not available     #
# (missing: pandas.NA) apart from NaN, the result of a calculation that is undefined (such#
# as the HC2 standard error of an observation with leverage 1). Dates are in datetime     #
# columns.                                                                                #
###########################################################################################

def float_column(values):

    # A Float64 column, from a list that may hold missing. It is built from the values and a
    # mask because other ways of creating it turn NaN into missing.
    values = list(values)
    mask = np.array([ismissing(value) for value in values], dtype=bool)
    numbers = np.array([0.0 if is_missing else float(value) for value, is_missing in zip(values, mask)], dtype=float)
    return pd.arrays.FloatingArray(numbers, mask)


DATE_COLUMNS = ("treatment_time", "g1", "time", "gvar", "t")
STRING_COLUMNS = ("region", "policy", "estimate", "adoption", "period", "start_date", "end_date")
INTEGER_COLUMNS = ("n_t", "n", "n_controls")


def typed_table(columns, integers=()):

    # A DataFrame from columns given as lists, each with the dtype of its kind
    table = {}
    for name, values in columns.items():
        if name in DATE_COLUMNS:
            table[name] = to_datetimes(values)
        elif name in STRING_COLUMNS:
            table[name] = pd.Series(list(values), dtype=object).astype("str")
        elif name in INTEGER_COLUMNS or name in integers:
            table[name] = np.array(list(values), dtype=np.int64)
        else:
            table[name] = float_column(values)
    return pd.DataFrame(table)


###########################################################################################
# Section 2: DiDIntResult                                                                 #
###########################################################################################

def make_specs(values):

    # The specification as a named tuple with the given names and values. Its class is made here,
    # so pickle, which looks classes up by name, is told to call this function instead.
    class Specs(namedtuple("Specs", values)):
        __slots__ = ()

        def __reduce__(self):
            return make_specs, (self._asdict(),)

    return Specs(**values)


@dataclass(frozen=True, eq=False, repr=False)
class DiDIntResult:
    """The results of `didint`. Printing them shows a summary of the specification and of the estimates.

    Attributes
    ----------
    agg : pandas.DataFrame
        The top-level estimates, one row each. For most aggregations, and under common adoption, this is the
        single aggregate ATT. For the policy aggregations it is the ATT of each policy, preceded by the pooled ATT
        across policies when ``combine_policies=True`` (the column ``policy_weight`` then holds each policy's
        weight in the pooled ATT).
    sub : pandas.DataFrame
        The sub-aggregate ATTs of the chosen `agg`, one row each, identified by the leading column(s) (for example
        ``treatment_time`` under ``agg="cohort"``). ``weight`` is the weight of each sub-aggregate in the aggregate
        ATT (or in its policy's ATT); it is missing when the sub-aggregates are weighted equally (``weighting``
        ``"none"`` or ``"diff"``) and for ``agg="policy"``. Under common adoption (every treated region treated at the same time) the
        estimate is a single regression without sub-aggregates, and ``sub`` has no rows unless a policy
        aggregation is used.
    att_rt : pandas.DataFrame
        The ATT of each treated region (``region``) in each period (``t``) from its treatment time (``gvar``) on,
        from which every other estimate is computed, with the number of control regions behind it (``n_controls``)
        and the treated region's numbers of observations (``n_t`` in period ``t``; ``n`` in period ``t`` and in the
        period before treatment, ``g1``, together). It is empty under common adoption.
    specs : namedtuple
        The specification that was estimated (``specs.agg``, ``specs.ccc``, ``specs.weighting``, ``specs.nperm``,
        ``specs.seed``, the period length and date range, and so on). ``specs.adoption`` is ``"common"`` or
        ``"staggered"``; under common adoption ``specs.agg`` is ``"none"``, or ``"policy"`` with a policy
        aggregation.
    table : pandas.DataFrame
        Every result in one wide table.

    Notes
    -----
    In ``agg`` and ``sub``, the estimate is in ``att`` and its inference in ``se`` and ``pval``
    (heteroskedasticity-consistent standard error and p-value), ``jknife_se`` and ``jknife_pval`` (jackknife
    standard error and p-value) and ``ri_pval`` (randomization inference p-value). Entries that could not be
    computed are missing (``pandas.NA``); a calculation that is undefined gives NaN.

    Examples
    --------
    >>> result = didint("coll", "state", "year", data, treated_regions=regions, treatment_times=times)
    >>> print(result)            # a summary
    >>> result.agg               # the aggregate ATT with its standard errors and p-values
    >>> result.sub               # the sub-aggregate ATTs
    >>> result.coef()            # the aggregate ATT as a Series
    >>> result.to_dataframe()    # everything in one wide table
    """

    agg: pd.DataFrame
    sub: pd.DataFrame
    att_rt: pd.DataFrame
    specs: tuple
    table: pd.DataFrame

    def _estimates_table(self, level):

        # The table of top-level estimates ("agg") or of sub-aggregate ATTs ("sub")
        if level not in ("agg", "sub"):
            raise DiDIntError("'level' must be \"agg\" or \"sub\".")
        return self.agg if level == "agg" else self.sub

    def coef(self, level="agg"):
        """The ATT estimates, as a Series.

        Parameters
        ----------
        level : {"agg", "sub"}, default "agg"
            The top-level estimates (``"agg"``: the aggregate ATT or, for the policy aggregations, the pooled
            ATT and the ATT of each policy) or the sub-aggregate ATTs (``"sub"``).
        """
        return self._estimates_table(level)["att"].copy()

    def stderror(self, level="agg", type="hc"):
        """The standard errors of the estimates that ``coef(level)`` returns, as a Series.

        Parameters
        ----------
        level : {"agg", "sub"}, default "agg"
            The top-level estimates or the sub-aggregate ATTs.
        type : {"hc", "jackknife"}, default "hc"
            Heteroskedasticity-consistent or jackknife standard errors.
        """
        if type not in ("hc", "jackknife"):
            raise DiDIntError("'type' must be \"hc\" or \"jackknife\".")
        return self._estimates_table(level)["se" if type == "hc" else "jknife_se"].copy()

    def coefnames(self, level="agg"):
        """The labels of the estimates that ``coef(level)`` returns, as a list of strings."""
        table = self._estimates_table(level)
        if level == "agg":
            return table["estimate"].tolist()
        if self.specs.agg == "none":
            return []

        # A sub-aggregate is labelled by the values of its key columns
        keys = [col for col, _ in estimator.SUB_AGG_SPECS[self.specs.agg].keys]
        labels = zip(*(column_labels(table[key]) for key in keys))
        return ["; ".join(row) for row in labels]

    def to_dataframe(self):
        """Every result in one wide table (a copy of the field ``table``)."""
        return self.table.copy()

    def summary(self):
        """The printed summary, as a string."""
        return summary_text(self)

    def __repr__(self):
        return summary_text(self)


def coef(result, level="agg"):
    """The ATT estimates of a `DiDIntResult`; see `DiDIntResult.coef`."""
    return result.coef(level)


def stderror(result, level="agg", type="hc"):
    """The standard errors of a `DiDIntResult`; see `DiDIntResult.stderror`."""
    return result.stderror(level, type)


def coefnames(result, level="agg"):
    """The labels of the estimates of a `DiDIntResult`; see `DiDIntResult.coefnames`."""
    return result.coefnames(level)


###########################################################################################
# Section 3: Building it from the table of results                                        #
###########################################################################################

# Columns of the `agg` and `sub` tables, with the prefix that the same quantity carries in the
# wide table of results (for example "se" is "se_att_cohort" there)
ESTIMATE_COLUMNS = {"att": "", "se": "se_", "pval": "pval_", "jknife_se": "jknifese_",
                    "jknife_pval": "jknifepval_", "ri_pval": "ri_pval_"}


def estimate_columns(results, name, rows):

    # The estimate named `name` in the wide table (for example "agg_att") with its inference, taken
    # from the given rows, as columns named as in ESTIMATE_COLUMNS
    return {column: [results[prefix + name][row] for row in rows] for column, prefix in ESTIMATE_COLUMNS.items()}


def build_result(results, att_rt, specs):

    # Arrange the wide table of results (a dictionary of columns with one row per sub-aggregate,
    # top-level estimates on the first row or on the first row of each policy) into the tables
    # of a DiDIntResult
    specs = make_specs(specs)
    table = typed_table(results)

    # Common adoption without policies: the table is the aggregate ATT alone. There are no
    # sub-aggregates, so `sub` has the usual columns and no rows.
    if specs.agg == "none":
        agg = typed_table({"estimate": ["Aggregate ATT"], **estimate_columns(results, "agg_att", [0])})
        sub = typed_table({column: [] for column in [*ESTIMATE_COLUMNS, "weight"]})
        return DiDIntResult(agg, sub, att_rt, specs, table)
    spec = estimator.SUB_AGG_SPECS[specs.agg]

    # Sub-aggregates: their key columns, then the estimate with its inference and its weight
    rows = range(len(results["nperm"]))
    sub = typed_table({**{col: results[col] for col, _ in spec.keys}, **estimate_columns(results, spec.suffix, rows),
                       "weight": results["weights"]})

    # Top-level estimates
    if not estimator.is_policy_agg(specs.agg):
        agg = typed_table({"estimate": ["Aggregate ATT"], **estimate_columns(results, "agg_att", [0])})
    else:
        policies = list(dict.fromkeys(results["policy"]))
        first_rows = [results["policy"].index(p) for p in policies]
        columns = {"estimate": [f"Policy {p}" for p in policies], **estimate_columns(results, "att_p", first_rows)}
        if specs.combine_policies:
            columns["policy_weight"] = [results["policy_weights"][row] for row in first_rows]
            pooled = {"estimate": ["Pooled ATT"], **estimate_columns(results, "att_pool", [0]), "policy_weight": [missing]}
            columns = {name: pooled[name] + columns[name] for name in columns}
        agg = typed_table(columns)

    # The ATT of each treated region and period; the policy only matters for the policy
    # aggregations. Under common adoption there are none and the table is empty.
    if len(att_rt) > 0:
        columns = {col: att_rt[col].tolist() for col in att_rt.columns if col != "policy" or estimator.is_policy_agg(specs.agg)}
        att_rt = typed_table(columns, integers=("periods_post_treat",))
    return DiDIntResult(agg, sub, att_rt, specs, table)


###########################################################################################
# Section 4: Display                                                                      #
###########################################################################################

MODEL_LABELS = {"hom": "Homogeneous DID-INT", "region": "Region-Varying DID-INT",
                "time": "Time-Varying DID-INT", "add": "Two One-Way DID-INT",
                "int": "Two-Way DID-INT"}

GROUP_LABELS = {"cohort": "treatment time", "simple": "treatment time and period",
                "region": "treated region", "rgt": "treated region and period",
                "time": "periods since treatment", "calendar": "period",
                "policy": "policy", "policy_gt": "policy, treatment time and period",
                "policy_cohort": "policy and treatment time", "policy_calendar": "policy and period",
                "policy_time": "policy and periods since treatment"}

# Number of sub-aggregate ATTs printed in the summary; the rest are in the `sub` field
MAX_ROWS_SHOWN = 20


def format_number(value):

    # A number with 6 significant digits. One from 100,000 on that lost its decimals is written
    # as 1.34231e5, because 134231.0 would look exact.
    text = f"{value:.6g}"
    if "." not in text and abs(value - float(text)) > 0.05:
        text = f"{float(text):.5e}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        mantissa = mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa
        return f"{mantissa if '.' in mantissa else mantissa + '.0'}e{int(exponent)}"
    return text if "." in text or not np.isfinite(value) else text + ".0"


def column_labels(column):

    # The values of a key column as strings; whole numbers without decimals
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        return column.dt.strftime("%Y-%m-%d").tolist()
    return [str(int(value)) if isinstance(value, float) and value == int(value) else str(value) for value in column]


def table_text(table):

    # A table as text: the column names, a line and the rows. Numbers are aligned at their decimal
    # points, everything else to the left.
    lines = [""] * (len(table) + 1)
    for name in table.columns:
        column = table[name]
        if pd.api.types.is_float_dtype(column.dtype):
            cells = ["missing" if ismissing(value) else "NaN" if value != value else format_number(value) for value in column]
            before = [cell.find(".") if "." in cell else len(cell) for cell in cells]
            cells = [" " * (max(before, default=0) - width) + cell for cell, width in zip(cells, before)]
            block = max(map(len, cells), default=0)
            cells = [cell.ljust(block).rjust(len(name)) for cell in cells]
        else:
            cells = column_labels(column)
        width = max(map(len, [name, *cells]))
        lines = [line + " " + cell.ljust(width) + " " for line, cell in zip(lines, [name, *cells])]
    rule = "-" * len(lines[0])
    return "\n".join([lines[0].rstrip(), rule, *(line.rstrip() for line in lines[1:])])


def summary_text(result):

    # Summary: the specification, the top-level estimates and the sub-aggregate ATTs
    specs = result.specs
    lines = ["DID-INT results", f"  Outcome:          {specs.outcome}"]
    if specs.covariates:
        lines += [f"  Model:            {MODEL_LABELS[specs.ccc]} (ccc = \"{specs.ccc}\")",
                  f"  Covariates:       {', '.join(specs.covariates)}"]
    else:
        lines.append("  Model:            No covariates")
    if specs.adoption == "common":
        lines.append("  Adoption:         common (one regression on region and period effects"
                     + (" per policy)" if specs.agg == "policy" else ")"))
    else:
        lines.append(f"  Aggregation:      \"{specs.agg}\" (by {GROUP_LABELS[specs.agg]})")
    lines += [f"  Weighting:        \"{specs.weighting}\"",
              "  Controls:         " + ("never-treated and not-yet-treated regions" if specs.notyet else "never-treated regions"),
              f"  Periods:          {specs.period}, from {specs.start_date} to {specs.end_date}",
              f"  Standard errors:  {specs.hc.upper()} (se) and jackknife (jknife_se)",
              "  Permutations:     " + ("randomization inference was not performed" if ismissing(specs.nperm)
                                        else f"{specs.nperm} (seed {specs.seed})")]

    if not estimator.is_policy_agg(specs.agg):
        title = "Aggregate ATT"
    else:
        title = "Pooled ATT and ATT by policy" if specs.combine_policies else "ATT by policy"
    lines += ["", title, table_text(result.agg)]

    # For agg = "policy" the sub-aggregates are the policies' ATTs shown above, and common
    # adoption without policies has none
    if specs.agg not in ("policy", "none"):
        n_sub = len(result.sub)
        lines += ["", f"Sub-aggregate ATTs by {GROUP_LABELS[specs.agg]} ({n_sub})", table_text(result.sub.head(MAX_ROWS_SHOWN))]
        if n_sub > MAX_ROWS_SHOWN:
            lines.append(f"  ... and {n_sub - MAX_ROWS_SHOWN} more; see the `sub` field for all of them")
    return "\n".join(lines)
