###########################################################################################
# data_checks.py: argument checks and data cleaning shared by didint() and didint_plot()  #
#                                                                                         #
#   Section 1: Types of columns and arguments                                             #
#   Section 2: Checks of single arguments                                                 #
#   Section 3: Treatment assignment (gvar, treated_regions, treatment_times, policies)    #
#   Section 4: Columns, missing values and regions                                        #
#   Section 5: Dates                                                                      #
#   Section 6: Covariates                                                                 #
###########################################################################################

import datetime
import numbers
import re

import numpy as np
import pandas as pd

from ._messages import DiDIntError, join, quoted_list, warn
from .date_helpers import DATE_FORMATS, parse_string_to_date_didint, to_date, to_dates, to_datetimes

###########################################################################################
# Section 1: Types of columns and arguments                                               #
###########################################################################################

NUMBER_TYPES = ("integer", "float", "boolean")


def value_type(values):

    # The type of the non-missing values of a column or of a list: "integer", "float",
    # "boolean", "string", "date", or another name that is not supported. Columns of dtype
    # object are judged by the values they hold.
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.CategoricalDtype):
        return value_type(pd.Series(values.cat.categories))
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind in ("floating", "mixed-integer-float", "decimal"):
        return "float"
    if kind in ("date", "datetime", "datetime64"):
        return "date"
    return kind


def is_number_type(values):
    return value_type(values) in NUMBER_TYPES


def as_list(values):

    # An argument that may be a single value, a list, an array or a column, as a list; None stays None
    if values is None or isinstance(values, list):
        return values
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return [values]
    return list(values)


def is_missing_value(value):

    # A single value that counts as missing: None, NaN, NaT or pandas.NA
    return value is None or value is pd.NaT or value is pd.NA or value != value


def label_string(value):

    # A region or a policy as a string. A whole number has no decimals, also when it is stored
    # as a float, which is how pandas keeps a column of integers with missing values.
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
        return str(int(value)) if value == int(value) else str(float(value))
    return str(value)


def distinct_values(column):

    # The distinct values of a column in the order in which they appear, as a list
    return column.astype(object).unique().tolist() if isinstance(column.dtype, pd.CategoricalDtype) else column.unique().tolist()


###########################################################################################
# Section 2: Checks of single arguments                                                   #
###########################################################################################

def data_type_check(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' needs to be a pandas DataFrame.")
    if len(data) == 0:
        raise DiDIntError("The data have no rows.")


def is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def hc_checks(hc):

    # The HC covariance estimator as one of "hc0", ..., "hc4", from a number or a string
    options = ["hc0", "hc1", "hc2", "hc3", "hc4"]
    if is_number(hc):
        if round(hc) not in (0, 1, 2, 3, 4):
            raise DiDIntError("'hc' must be one of 0, 1, 2, 3, or 4.")
        hc = f"hc{round(hc)}"
    hc = re.sub(r"\s", "", str(hc)).lower()
    if hc not in options:
        raise DiDIntError(f"'hc' must be one of {','.join(options)}")
    return hc


def check_option(value, name, options):

    # A string argument in lower case, after checking that it is one of the options
    value = str(value).lower()
    if value not in options:
        raise DiDIntError(f"'{name}' must be one of {quoted_list(options)}")
    return value


def check_positive_integer(value, name):

    # A numeric argument rounded to an integer, which must be at least 1
    if not is_number(value) or not np.isfinite(value) or round(value) < 1:
        raise DiDIntError(f"'{name}' must be a positive integer.")
    return round(value)


def check_ri_kernel_cutoff(ri_kernel_cutoff):

    # The kernel smoothing cutoff as a non-negative integer; None or False turn kernel
    # smoothing off (the same as 0)
    if ri_kernel_cutoff is None or ri_kernel_cutoff is False:
        return 0
    if not is_number(ri_kernel_cutoff) or not np.isfinite(ri_kernel_cutoff) or round(ri_kernel_cutoff) < 0:
        raise DiDIntError("'ri_kernel_cutoff' must be a non-negative integer, or None or False to turn kernel smoothing off.")
    return round(ri_kernel_cutoff)


def check_date_format(date_format):

    # The date format in lower case, after checking that it is a supported format or at least
    # only made of years, months, days and separators. None if none was given.
    if date_format is None:
        return None
    date_format = str(date_format).lower()
    if date_format not in DATE_FORMATS and not re.fullmatch(r"[ymd/\-. ]+", date_format):
        raise DiDIntError(f"'date_format' was not recognized. Try one of {quoted_list(DATE_FORMATS)}.")
    return date_format


def check_treated_regions(treated_regions, treatment_times):

    # `treated_regions` and `treatment_times` as lists of the same length, with each region
    # listed once. A single treatment time applies to every treated region. `treated_regions`
    # may be None (didint_plot does not always need it).
    treated_regions, treatment_times = as_list(treated_regions), as_list(treatment_times)
    if len(treatment_times) == 0:
        raise DiDIntError("'treatment_times' must have at least one entry.")
    if treated_regions is None:
        return treated_regions, treatment_times

    if len(treatment_times) == 1 and len(treated_regions) > 1:
        treatment_times = treatment_times * len(treated_regions)
    if len(treatment_times) != len(treated_regions):
        raise DiDIntError("'treatment_times' should either be the same length as the 'treated_regions' vector or of length 1.")
    if len(set(treated_regions)) != len(treated_regions):
        repeated = dict.fromkeys(r for r in treated_regions if treated_regions.count(r) > 1)
        raise DiDIntError("Each treated region can only have one treatment time, but the following regions are listed more than once "
                          "in 'treated_regions' (or have more than one value in the 'gvar' column): "
                          f"{join(map(label_string, repeated))}.")
    return treated_regions, treatment_times


def check_whole_years(years, name):

    # Numeric dates are years. A fractional one (such as 2003.75 for a quarter) is not rounded,
    # which could put the observation in the wrong year.
    fractional = [year for year in years if not is_missing_value(year) and abs(year - round(year)) > 1e-6]
    if fractional:
        raise DiDIntError(f"Found fractional years in {name} (such as {fractional[0]}). Use whole years, or dates (see the "
                          "'date_format' argument).")


def start_end_date_checks(date_value, date_name, date_format):
    if date_value is None:
        return None

    # If it's a number or string, convert to a date; otherwise it must already be a date
    if is_number(date_value):
        if not np.isfinite(date_value):
            raise DiDIntError(f"'{date_name}' cannot be missing or infinite.")
        check_whole_years([date_value], f"'{date_name}'")
        date_value = round(date_value)
        if len(str(date_value)) != 4:
            raise DiDIntError(f"If '{date_name}' is a number it must be 4 digits long.")
        return datetime.date(date_value, 1, 1)
    if isinstance(date_value, str):
        if date_format is None:
            raise DiDIntError(f"If '{date_name}' is entered as a string, please specify 'date_format'.")
        return parse_string_to_date_didint(date_value, date_format)
    if value_type([date_value]) != "date":
        raise DiDIntError(f"'{date_name}' must be a string, a number (a year) or a date.")
    return to_date(date_value)


###########################################################################################
# Section 3: Treatment assignment (gvar, treated_regions, treatment_times, policies)      #
###########################################################################################

def check_columns(columns, data):

    # Ensure that the columns exist in the data, and only once
    missing_cols = [col for col in columns if col not in data.columns]
    if missing_cols:
        raise DiDIntError(f"The following columns could not be found in the data {join(missing_cols)}")
    repeated = [col for col in dict.fromkeys(columns) if isinstance(data[col], pd.DataFrame)]
    if repeated:
        raise DiDIntError(f"The data have more than one column named {join(repeated)}")


def clean_region_names(treated_regions):

    # Treated regions without spaces before or after their names, as in clean_region_column
    if isinstance(treated_regions, str):
        return treated_regions.strip()
    if treated_regions is None:
        return None
    return [r.strip() if isinstance(r, str) else r for r in as_list(treated_regions)]


def clean_region_column(data, region):

    # The data without spaces before and after the names in the region column (the user's data
    # are not changed)
    if region not in data.columns or isinstance(data[region], pd.DataFrame):
        return data
    spaced = [r for r in distinct_values(data[region]) if isinstance(r, str) and r != r.strip()]
    if not spaced:
        return data
    names = {r: r.strip() for r in spaced}
    return data.assign(**{region: [names.get(r, r) if isinstance(r, str) else r for r in data[region].tolist()]})


def gvar_or_treatment_times(gvar, treatment_times, treated_regions, data, region, event=False, check="estimate_didint"):

    # The treated regions and their treatment times, from the `gvar` column or from the
    # `treated_regions` and `treatment_times` arguments (one or the other)
    if gvar is None:
        # treatment_times method being used
        if treatment_times is None:
            raise DiDIntError("If 'gvar' is not specified, then 'treatment_times' must be specified!")

        # Check treated_regions only when needed
        if treated_regions is None and (event or check == "estimate_didint"):
            raise DiDIntError("If 'gvar' is not specified, then 'treated_regions' must also be specified!")

        for name, values in [("treatment_times", treatment_times), ("treated_regions", treated_regions)]:
            if any(is_missing_value(value) or is_infinite_value(value) for value in as_list(values) or []):
                raise DiDIntError(f"'{name}' cannot contain missing or infinite values.")
        if treated_regions is not None and len(as_list(treated_regions)) == 0:
            raise DiDIntError("No treated regions were found: 'treated_regions' is empty.")
        return as_list(treated_regions), as_list(treatment_times)

    # gvar method is being used: a region is treated if its gvar is not missing, not 0 and not blank text
    # (an infinite one counts as missing)
    if treatment_times is not None or treated_regions is not None:
        raise DiDIntError("If 'gvar' is specified, do not specify 'treatment_times' and 'treated_regions'!")
    check_columns([region, gvar], data)
    pairs = pd.DataFrame({"region": data[region], "gvar": data[gvar]}).drop_duplicates().dropna()
    pairs = pairs[[not is_blank(r) for r in pairs["region"]]]
    if infinite_values(data[gvar]).any():
        warn("Found infinite values in the 'gvar' column. They are treated as missing: those regions count as never treated.")
    pairs = [(r, g) for r, g in zip(pairs["region"].tolist(), pairs["gvar"].tolist())
             if not is_infinite_value(g) and not (is_blank(g) or g in ("0", "0.0") if isinstance(g, str) else is_number(g) and g == 0)]
    if not pairs:
        raise DiDIntError("No treated regions were found: every value of the 'gvar' column is missing or 0.")
    return [r for r, _ in pairs], [g for _, g in pairs]


# Policy label of every treated region when neither `pvar` nor `treated_policies` is given
DEFAULT_POLICY = "1"


def normalize_policy_label(value):

    # A policy label as a string, or None for "no policy": missing, 0, "0" or ""
    if is_missing_value(value) or (isinstance(value, (numbers.Real, np.bool_)) and value == 0):
        return None
    if isinstance(value, (bool, np.bool_)):
        value = int(value)
    label = label_string(value).strip()
    return None if label in ("", "0", "0.0") else label


def policy_assignments(pvar, treated_policies, treated_regions, gvar, data, region):

    # Policy of each treated region, keyed by the region as a string. Mirrors gvar /
    # treatment_times: `pvar` names a column holding each region's policy, `treated_policies`
    # gives one policy per element of `treated_regions`; use one or the other. Without either,
    # every treated region has the same policy.
    if pvar is not None and treated_policies is not None:
        raise DiDIntError("Specify either 'pvar' or 'treated_policies', not both!")
    if pvar is None and treated_policies is None:
        return {label_string(r): DEFAULT_POLICY for r in treated_regions}

    if treated_policies is not None:
        if gvar is not None:
            raise DiDIntError("'treated_policies' is matched to 'treated_regions' by position, so it cannot be used with 'gvar'. "
                              "Use 'pvar' instead.")
        policies = as_list(treated_policies)
        if len(policies) == 1 and len(treated_regions) > 1:
            policies = policies * len(treated_regions)
        if len(policies) != len(treated_regions):
            raise DiDIntError("'treated_policies' should either be the same length as the 'treated_regions' vector or of length 1.")
        labels = [normalize_policy_label(policy) for policy in policies]
        if None in labels:
            raise DiDIntError("Every treated region needs a policy: 'treated_policies' cannot contain missing, 0, \"0\" or \"\".")
        return {label_string(r): label for r, label in zip(treated_regions, labels)}

    # pvar: the policy must be constant within a region and present for every treated region
    if pvar not in data.columns:
        raise DiDIntError(f"The 'pvar' column {pvar} could not be found in the data.")
    check_columns([region, pvar], data)
    pairs = pd.DataFrame({"region": data[region], "policy": data[pvar]}).drop_duplicates()
    labels_of_region = {}
    for r, policy in zip(pairs["region"].tolist(), pairs["policy"].tolist()):
        label = normalize_policy_label(policy)
        if label is not None and not is_missing_value(r):
            labels_of_region.setdefault(r, {})[label] = None
    assignments = {}
    regions_in_data = set(pairs["region"].tolist())
    for r in treated_regions:
        if r not in regions_in_data:     # ignored, with a warning (validate_treated_regions)
            continue
        labels = list(labels_of_region.get(r, {}))
        if not labels:
            raise DiDIntError(f"No policy found in the 'pvar' column {pvar} for treated region {label_string(r)}.")
        if len(labels) > 1:
            raise DiDIntError(f"The 'pvar' column {pvar} is not constant within region {label_string(r)}: found {join(labels)}.")
        assignments[label_string(r)] = labels[0]
    return assignments


def validate_treated_regions(treated_regions, treatment_times, data_copy):

    # Drop, with a warning, the treated regions that are not in the data
    known = distinct_values(data_copy["region_71X9yTx"])
    missing_regions = [r for r in treated_regions if r not in set(known)]
    if missing_regions:
        warn(f"The following 'treated_regions' could not be found in the data {join(map(label_string, missing_regions))}.\n"
             f"Only found the following regions {join(map(label_string, known))}")
        kept = [(r, t) for r, t in zip(treated_regions, treatment_times) if r not in missing_regions]
        if not kept:
            raise DiDIntError("No valid 'treated_regions' were found in the data.")
        treated_regions, treatment_times = [r for r, _ in kept], [t for _, t in kept]
    return treated_regions, treatment_times


def drop_treated_regions_without_window(data_copy, treated_regions, treatment_times):

    # Under common adoption, drop the treated regions that are not observed both before their
    # treatment time and from it on: they say nothing about the change at treatment
    limits = data_copy.groupby("region_71X9yTx", observed=True)["time_71X9yTx"].agg(["min", "max"])
    keep = [to_date(limits.at[r, "min"]) < g <= to_date(limits.at[r, "max"]) for r, g in zip(treated_regions, treatment_times)]
    if not all(keep):
        dropped = [r for r, kept in zip(treated_regions, keep) if not kept]
        warn("The following treated regions are not observed both before and from their treatment time. They are left out of the "
             f"analysis: {join(map(label_string, dropped))}")
        data_copy = data_copy[~data_copy["region_71X9yTx"].isin(dropped)]
        treated_regions = [r for r, kept in zip(treated_regions, keep) if kept]
        treatment_times = [g for g, kept in zip(treatment_times, keep) if kept]
    return data_copy, treated_regions, treatment_times


def drop_unused_treated_regions(data_copy, treated_regions, treatment_times, match_to_these_dates, time_to_index, use_pre_controls,
                                hint=""):

    # Under staggered adoption, drop the treated regions that enter no estimate: no ATT(r,t) can
    # be computed for them (for example because they are not observed in the period before their
    # treatment) and they are not a control for another cohort either. They are left out of the
    # first stage and of the inference as well. `hint` is added to the warning (see start_date_hint).

    # observed[i, p]: does region i have observations in period p?
    region_codes, regions = pd.factorize(data_copy["region_71X9yTx"])
    regions = regions.tolist()
    period_codes, dates = pd.factorize(data_copy["time_71X9yTx"])
    periods = np.array([time_to_index[date] for date in to_dates(dates)])
    observed = np.zeros((len(regions), len(match_to_these_dates)), dtype=bool)
    observed[region_codes, periods[period_codes]] = True

    # Treatment period of every region (-1 without one)
    region_index = {r: i for i, r in enumerate(regions)}
    treated_from = np.full(len(regions), -1)
    for r, g in zip(treated_regions, treatment_times):
        treated_from[region_index[r]] = time_to_index[g]

    # Regions with an ATT(r,t), and the controls of those ATT(r,t)'s
    has_att, is_control = np.zeros(len(regions), dtype=bool), np.zeros(len(regions), dtype=bool)
    for g in np.unique(treated_from[treated_from >= 0]):
        for t in range(g, len(match_to_these_dates)):
            both_periods = observed[:, g - 1] & observed[:, t]
            treated = both_periods & (treated_from == g)
            controls = both_periods & ((treated_from < 0) | (use_pre_controls & (treated_from > t)))
            if treated.any() and controls.any():
                has_att |= treated
                is_control |= controls
    if not has_att.any():     # the error comes with the long differences
        return data_copy, treated_regions, treatment_times

    unused = {regions[i] for i in np.flatnonzero((treated_from >= 0) & ~has_att & ~is_control)}
    if unused:
        warn("No ATT can be computed for the following treated regions, because there are no observations of them (or of any control "
             "region) in the period before their treatment and in a period from their treatment on. They are left out of the analysis: "
             f"{join(label_string(r) for r in treated_regions if r in unused)}{hint}")
        data_copy = data_copy[~data_copy["region_71X9yTx"].isin(list(unused))]
        kept = [(r, t) for r, t in zip(treated_regions, treatment_times) if r not in unused]
        treated_regions, treatment_times = [r for r, _ in kept], [t for _, t in kept]
    return data_copy, treated_regions, treatment_times


###########################################################################################
# Section 4: Columns, missing values and regions                                          #
###########################################################################################

def select_columns(data, outcome, region, time, covariates):

    # A DataFrame with only the columns that are used, which shares them with `data`; columns
    # added to it are not added to `data`. Columns that are missing are left for validate_data.
    used = dict.fromkeys([outcome, region, time, *(covariates or [])])
    present = [col for col in used if col in data.columns]
    check_columns(present, data)
    data_copy = data[present].reset_index(drop=True)
    for col in present:
        # A categorical region, time or outcome is used by its values; covariates stay factors
        if isinstance(data_copy[col].dtype, pd.CategoricalDtype) and col in (outcome, region, time):
            dtype = data_copy[col].cat.categories.dtype
            if pd.api.types.is_integer_dtype(dtype) and data_copy[col].isna().any():
                dtype = "Int64"     # (integers that can be missing)
            data_copy[col] = data_copy[col].astype(dtype)
    return data_copy


def validate_data(data_copy, outcome, region, time, covariates, treatment_times, date_format, warn_missing_covariates=True):

    # Ensure the specified outcome, region, and time columns exist in the data
    check_columns([outcome, region, time], data_copy)

    # Ensure the outcome variable is a numeric variable and create outcome column
    if not is_number_type(data_copy[outcome]):
        raise DiDIntError(f"Column '{outcome}' must be numeric, but found {value_type(data_copy[outcome])}")
    data_copy = data_copy.assign(outcome_71X9yTx=data_copy[outcome].to_numpy(dtype=float, na_value=np.nan))
    data_copy = infinite_to_missing(data_copy, "outcome_71X9yTx", "'outcome'")
    data_copy = infinite_to_missing(data_copy, time, "'time'")
    data_copy = blank_to_missing(data_copy, region, "'region'")
    data_copy = blank_to_missing(data_copy, time, "'time'")

    # Check that the specified covariates exist
    if covariates is not None:
        missing_cov = [col for col in covariates if col not in data_copy.columns]
        if missing_cov:
            raise DiDIntError(f"The following covariates could not be found in the data {join(missing_cov)}")
        for cov in covariates:
            data_copy = infinite_to_missing(data_copy, cov, f"'{cov}'")
            data_copy = blank_to_missing(data_copy, cov, f"'{cov}'")
    elif warn_missing_covariates:
        warn("No covariates specified!")

    # Ensure that treatment_times, if a number, are all 4 digit entries
    treatment_times_numeric = is_number_type(treatment_times)
    if treatment_times_numeric:
        check_whole_years(treatment_times, "the treatment times")
        treatment_times = [round(t) for t in treatment_times]
        if date_format is not None and date_format.lower() != "yyyy":
            raise DiDIntError("If 'treatment_times' are entered as a number, the 'date_format' must be \"yyyy\".")
        unique_lengths = {len(str(t)) for t in treatment_times}
        if len(unique_lengths) > 1:
            raise DiDIntError("Detected multiple unique date_formats in 'treatment_times'.")
        if unique_lengths != {4}:
            raise DiDIntError("If 'treatment_times' are entered as numbers, they must all be 4 digits long in 'yyyy' date_format. "
                              f"'treatment_times' found are {join(treatment_times)}")
        treatment_times = [datetime.date(t, 1, 1) for t in treatment_times]

    # A numeric time column must hold 4 digit years
    time_column_numeric = is_number_type(data_copy[time])
    if time_column_numeric:
        check_whole_years(distinct_values(data_copy[time]), "the 'time' column")
        distinct = [round(t) for t in distinct_values(data_copy[time]) if not is_missing_value(t)]
        unique_time_lengths = list(dict.fromkeys(len(str(t)) for t in distinct))
        if unique_time_lengths != [4]:
            raise DiDIntError("The 'time' column was found to be numeric but consisting of values of ambiguous date formatting "
                              "(i.e. not consistent 4 digit entries.\n"
                              f"Found entries of the following lengths {join(unique_time_lengths)}")

    if time_column_numeric != treatment_times_numeric:
        raise DiDIntError("If 'time' column is numeric or 'treatment_times' is numeric, then both must be numeric.")

    return data_copy, treatment_times


def is_infinite_value(value):
    return isinstance(value, (float, np.floating)) and bool(np.isinf(value))


def infinite_values(column):

    # Which entries of a column are infinite
    if value_type(column) != "float":
        return np.zeros(len(column), dtype=bool)
    if isinstance(column.dtype, pd.CategoricalDtype):
        column = column.astype(object)
    return np.isinf(column.to_numpy(dtype=float, na_value=np.nan))


def infinite_to_missing(data_copy, column, label):

    # Infinite values (the result of log(0) or of a division by zero) become missing, with a warning
    infinite = infinite_values(data_copy[column])
    if infinite.any():
        warn(f"Found infinite values in the {label} column (they can come from a division by zero or from log(0)). Treating them "
             "as missing.")
        data_copy = data_copy.assign(**{column: data_copy[column].mask(infinite)})
    return data_copy


def is_blank(value):
    return isinstance(value, str) and not value.strip()


def blank_to_missing(data_copy, column, label):

    # Text that is empty or has only spaces is not a category, a region or a date but missing, with a warning
    if value_type(data_copy[column]) == "string":
        blank = [text for text in distinct_values(data_copy[column]) if is_blank(text)]
        if blank:
            warn(f"Found blank text in the {label} column. Treating it as missing.")
            data_copy = data_copy.assign(**{column: data_copy[column].mask(data_copy[column].isin(blank))})
    return data_copy


def drop_missing_rows(data_copy, column, label):

    # Drop the rows where `column` is missing, with a warning that names the column as `label`
    is_missing = data_copy[column].isna().to_numpy()
    if is_missing.any():
        warn(f"Found missing values in the {label} column. Dropping those rows.")
        data_copy = data_copy[~is_missing]
    return data_copy


def check_missing_vals(data_copy, region, time, covariates):

    # Drop the rows with a missing outcome, region, time or covariate
    data_copy = drop_missing_rows(data_copy, "outcome_71X9yTx", "'outcome'")
    data_copy = drop_missing_rows(data_copy, region, "'region'")
    data_copy = drop_missing_rows(data_copy, time, "'time'")
    for cov in covariates or []:
        data_copy = drop_missing_rows(data_copy, cov, f"'{cov}'")
    if len(data_copy) == 0:
        raise DiDIntError("No observations are left after dropping those with missing values.")
    return data_copy


def validate_region_types(treated_regions, data_copy, region):

    # Validate that treated_regions and the region column have compatible types.
    # Both must be either numeric or string types.
    treated_regions_type, region_column_type = value_type(treated_regions), value_type(data_copy[region])
    both_numbers = treated_regions_type in NUMBER_TYPES and region_column_type in NUMBER_TYPES
    if not both_numbers and not treated_regions_type == region_column_type == "string":
        raise DiDIntError(f"'treated_regions' and the 'region' column ({region}) must both be numerical or both be strings.\n"
                          f"Instead, found 'treated_regions' {treated_regions_type} and '{region}' {region_column_type}.")


def validate_string_treated_regions(data_copy, treated_regions=None):

    # Convert the regions (and the treated regions) to strings
    codes, regions = pd.factorize(data_copy["region_71X9yTx"])
    regions = np.array([label_string(r) for r in regions.tolist()], dtype=object)
    data_copy = data_copy.assign(region_71X9yTx=pd.Series(regions[codes], index=data_copy.index, dtype=object))
    if treated_regions is None:
        return data_copy, treated_regions
    treated_regions = [label_string(r) for r in treated_regions]
    missing_regions = [r for r in treated_regions if r not in set(regions)]
    if missing_regions:
        raise DiDIntError(f"The regions {quoted_list(missing_regions)} could not be found among the regions in the data "
                          f"{quoted_list(regions)}")
    return data_copy, treated_regions


###########################################################################################
# Section 5: Dates                                                                        #
###########################################################################################

def get_sep_info(date):

    # Positions and types of the separators (/ or -) in a date string
    sep_positions = [i for i, c in enumerate(date) if c in "/-"]
    return sep_positions, list(dict.fromkeys(date[i] for i in sep_positions))


def check_date_strings(dates, name):

    # Check that every date string has the separators of the first one, in the same positions
    # (repeated strings are only looked at once)
    ref_positions, ref_sep_types = get_sep_info(dates[0])
    if len(ref_sep_types) > 1:
        raise DiDIntError(f"First date in {name} uses mixed separators: - and /.")
    for date in dict.fromkeys(dates):
        sep_positions, sep_types = get_sep_info(date)
        if sep_positions != ref_positions:
            entry = dates.index(date) + 1
            raise DiDIntError(f"{entry} Separator positions differs from the first date in {name} in date entry {entry} {date}")
        if len(sep_types) > 1:
            entry = dates.index(date) + 1
            raise DiDIntError(f"{entry} Date found in {name} (entry {entry}) which uses multiple separator types {date}")
        if sep_types != ref_sep_types:
            entry = dates.index(date) + 1
            raise DiDIntError(f"{entry} Date found in {name} (entry {entry} {date}) which uses different separator types from first date.")


def check_year_month_strings(dates, name):

    # Dates in the format "yyyym00" have one or two digits for the month, so their lengths differ
    for date in dict.fromkeys(dates):
        if not re.fullmatch(r"[0-9]{4}[mM][0-9]{1,2}", date):
            raise DiDIntError(f"With date_format = \"yyyym00\" every date must look like 2001m9 or 2001m12, but found {date} in {name}.")


def validate_and_convert_dates(data_copy, time, treatment_times, date_format, freq, start_date, end_date):

    # Validate date formats in time column and treatment_times, convert to dates,
    # validate freq argument, and filter data by date range.

    # Check that time column entries are all in the same date format
    time_type, treatment_times_type = value_type(data_copy[time]), value_type(treatment_times)
    year_month = date_format == "yyyym00"
    if time_type == "string":
        dates_str = data_copy[time].tolist()
        if year_month:
            check_year_month_strings(dates_str, "the 'time' column")
        elif len({len(date) for date in dict.fromkeys(dates_str)}) != 1:
            raise DiDIntError("Dates in the 'time' column are not all the same length!")
        check_date_strings(dates_str, "'time' column")

    # Check that treatment_times, if strings, are entered in the same date format
    if treatment_times_type == "string":
        check_date_strings(treatment_times, "'treatment_times'")
        if year_month:
            check_year_month_strings(treatment_times, "'treatment_times'")

    # Check that time column and treatment_times have the same date format if they are both strings
    if time_type == "string" and treatment_times_type == "string":
        if len(treatment_times[0]) != len(dates_str[0]) and not year_month:
            raise DiDIntError("'treatment_times' and 'time' column were found to have date strings with different lengths.")
        sep_positions_time, sep_types_time = get_sep_info(dates_str[0])
        sep_positions_treatment, sep_types_treatment = get_sep_info(treatment_times[0])
        if sep_positions_time != sep_positions_treatment:
            raise DiDIntError("'treatment_times' and 'time' column have different separator positions.")
        if sep_types_time != sep_types_treatment:
            raise DiDIntError("'treatment_times' and 'time' column have different separator types.")

    # Make the time column a column of dates (each distinct value is converted once)
    codes, distinct = pd.factorize(data_copy[time])
    if time_type in NUMBER_TYPES:
        distinct_dates = [datetime.date(round(year), 1, 1) for year in distinct.tolist()]
    elif time_type == "string":
        if date_format is None:
            raise DiDIntError("If 'time' column is a string column, must specify the 'date_format' argument.")
        distinct_dates = [parse_string_to_date_didint(date, date_format) for date in distinct.tolist()]
    elif time_type == "date":
        distinct_dates = [to_date(date) for date in distinct.tolist()]
    else:
        raise DiDIntError("'time' column must be a String, Date, or Number column.")
    data_copy = data_copy.assign(time_71X9yTx=to_datetimes(distinct_dates)[codes])

    # Convert treatment_times to dates
    if treatment_times_type == "date":
        treatment_times = [to_date(t) for t in treatment_times]
    elif treatment_times_type != "string":
        raise DiDIntError("'treatment_times' must be strings, dates, or numbers (years).")
    else:
        if date_format is None:
            raise DiDIntError("If 'treatment_times' are entered as strings, please specify 'date_format'.")
        treatment_times = [parse_string_to_date_didint(t, date_format) for t in treatment_times]

    # Check freq args
    if freq is not None:
        freq = str(freq).lower()
        freq_options = ["week", "weeks", "weekly", "day", "days", "daily", "month", "months", "monthly", "year", "years", "yearly"]
        if freq not in freq_options:
            raise DiDIntError(f"'freq' was not set to a valid option. Try one of {quoted_list(freq_options)}")

    # Keep the data between start_date and end_date (by default, the first and last dates in the data).
    # all_times holds the dates that are kept: the others do not affect the length of the periods.
    all_times = sorted(set(distinct_dates))
    if start_date is None:
        start_date = all_times[0]
    if end_date is None:
        end_date = all_times[-1]
    first, last = to_datetimes([start_date, end_date])
    times = data_copy["time_71X9yTx"].to_numpy()
    data_copy = data_copy[(times >= first) & (times <= last)]

    if len(data_copy) == 0:
        raise DiDIntError("After filtering by 'start_date' and 'end_date' found only 0 rows of data!")
    all_times = [date for date in all_times if start_date <= date <= end_date]

    return data_copy, treatment_times, start_date, end_date, all_times, freq


###########################################################################################
# Section 6: Covariates                                                                   #
###########################################################################################

def process_covariates(covariates, data_copy, ref, factor=None):

    # Convert categorical covariates into numeric dummy variable columns, one per category other
    # than the reference category (`ref`, or the first category), and numeric covariates to floats.
    # Columns of strings and categorical columns are categorical, and so are the numeric columns
    # named in `factor`. The categories are in the order of a categorical column and sorted
    # otherwise, so that the order of the dummies, which decides which one is dropped when they are
    # collinear, does not depend on the order of the rows.
    # A covariate with a single category is left out, with a warning. A dummy whose name is that of
    # another covariate gets an underscore after its name. A name in `factor` that is not a covariate
    # is ignored, with a warning.
    # Returns the data, the names of the covariate columns to use, and the covariates without those
    # left out.
    data_copy = data_copy.copy(deep=False)
    covariates, factor, ref = covariates or [], factor or [], ref or {}
    covariates_to_include, dummy_columns, single_category = [], {}, []

    def is_categorical(cov):
        column = data_copy[cov]
        return (isinstance(column.dtype, pd.CategoricalDtype) or value_type(column) == "string"
                or (cov in factor and value_type(column) in NUMBER_TYPES))

    for name in dict.fromkeys(factor):
        if name not in covariates:
            warn(f"'factor' contains '{name}', which is not one of the 'covariates'. It is ignored.")
    for name in sorted(ref, key=str):
        if name not in covariates:
            raise DiDIntError(f"'ref' gives a reference category for '{name}', which is not one of the 'covariates'.")
        if not is_categorical(name):
            raise DiDIntError(f"'ref' gives a reference category for '{name}', which is not a categorical covariate.")

    def dummy_name(name):
        while name in covariates or name in covariates_to_include:
            name += "_"
        return name

    for cov in covariates:
        column = data_copy[cov]
        if is_categorical(cov):
            if isinstance(column.dtype, pd.CategoricalDtype):
                # The categories as whole numbers, in their own order
                categories = column.cat.categories[np.unique(column.cat.codes)].tolist()
                values = column.cat.codes.to_numpy()
                codes = np.unique(values)
            else:
                values = column.to_numpy(dtype=float) if value_type(column) in NUMBER_TYPES else column.to_numpy(dtype=object)
                categories = codes = sorted(pd.unique(values).tolist())
            labels = [category_label(category) for category in categories]
            if len(categories) < 2:
                single_category.append(cov)
                continue

            reference = 0
            if cov in ref:
                refcat = category_label(ref[cov])
                if refcat not in labels:
                    raise DiDIntError(f"Reference category '{refcat}' not found in column '{cov}'.")
                reference = labels.index(refcat)

            # With two categories, one dummy for the category that is not the reference
            if len(categories) == 2:
                dummies = {f"{cov}_not_{labels[reference]}": values != codes[reference]}
            else:
                dummies = {f"{cov}_{labels[i]}": values == codes[i] for i in range(len(categories)) if i != reference}
            for name, dummy in dummies.items():
                name = dummy_name(name)
                dummy_columns[name] = np.asarray(dummy, dtype=float)
                covariates_to_include.append(name)
        elif value_type(column) in NUMBER_TYPES:
            data_copy[cov] = column.to_numpy(dtype=float)
            covariates_to_include.append(cov)
        else:
            raise DiDIntError(f"{cov} column was found to be ({value_type(column)}) neither numeric, nor a column of strings, nor "
                              "categorical!")
    if single_category:
        warn(f"The following covariates have only one category and are left out: {join(single_category)}")

    if dummy_columns:
        data_copy = data_copy.drop(columns=[name for name in dummy_columns if name in data_copy.columns])
        data_copy = pd.concat([data_copy, pd.DataFrame(dummy_columns, index=data_copy.index)], axis=1)
    return data_copy, covariates_to_include, [cov for cov in covariates if cov not in single_category]


def category_label(category):

    # A category as a string
    return label_string(int(category) if isinstance(category, (bool, np.bool_)) else category)
