###########################################################################################
# date_helpers.py: parsing dates and matching them to periods                             #
#                                                                                         #
#   Section 1: Converting between strings and dates                                       #
#   Section 2: The period grid and the matching of dates to periods                       #
###########################################################################################

import calendar
import datetime
import math
import re
from bisect import bisect_left, bisect_right
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._messages import DiDIntError, join, quoted_list, warn

###########################################################################################
# Section 1: Converting between strings and dates                                         #
###########################################################################################

# Date formats that the 'date_format' argument accepts. The last two are how Stata prints dates
# as strings, for example 25dec1991 and 1991m12.
DATE_FORMATS = ["yyyy/mm/dd", "yyyy-mm-dd", "yyyymmdd", "yyyy/dd/mm", "yyyy-dd-mm",
                "yyyyddmm", "dd/mm/yyyy", "dd-mm-yyyy", "ddmmyyyy", "mm/dd/yyyy",
                "mm-dd-yyyy", "mmddyyyy", "mm/yyyy", "mm-yyyy", "mmyyyy", "yyyy",
                "ddmonyyyy", "yyyym00"]

MONTH_ABBREVIATIONS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _date_pattern(date_format):

    # The regular expression of a date format. Next to a separator (/ or -) a part of the date
    # can have any number of digits, otherwise it has the number of digits that the format gives.
    separated = "/" in date_format or "-" in date_format
    pattern = ""
    for part in re.findall(r"y+|m+|d+|.", date_format):
        if part[0] in "ymd":
            pattern += f"(?P<{part[0]}>" + (r"\d+)" if separated else rf"\d{{{len(part)}}})")
        else:
            pattern += re.escape(part)
    return re.compile(pattern)


_DATE_PATTERNS = {date_format: _date_pattern(date_format) for date_format in DATE_FORMATS[:-2]}
_DATE_PATTERNS["ddmonyyyy"] = re.compile(r"(?P<d>\d{2})(?P<mon>[a-z]{3})(?P<y>\d+)")
_DATE_PATTERNS["yyyym00"] = re.compile(r"(?P<y>\d+)m(?P<m>\d+)")


def parse_string_to_date_didint(date, date_format):

    # Convert a string to a date, following the specified date_format
    if date_format not in DATE_FORMATS:
        raise DiDIntError(f"Please specify a date_format listed here {quoted_list(DATE_FORMATS)}.")
    match = _DATE_PATTERNS[date_format].fullmatch(str(date).strip().lower())
    try:
        parts = match.groupdict()
        month = MONTH_ABBREVIATIONS.index(parts["mon"]) + 1 if "mon" in parts else int(parts.get("m", 1))
        return datetime.date(int(parts["y"]), month, int(parts.get("d", 1)))
    except (AttributeError, ValueError):
        raise DiDIntError(f"The date \"{date}\" could not be read with date_format = \"{date_format}\".") from None


def parse_date_to_string_didint(date, date_format):

    # Convert a date to a string in the given format, including the formats in which Stata
    # prints dates (for example 25dec2020 or 2020m12)
    if date_format == "ddmonyyyy":
        return f"{date.day:02d}{MONTH_ABBREVIATIONS[date.month - 1]}{date.year:04d}"
    if date_format == "yyyym00":
        return f"{date.year:04d}m{date.month}"

    def date_part(match):
        width = len(match.group())
        if match.group()[0] == "y":
            return f"{date.year:0{width}d}"[-width:]
        return f"{date.month if match.group()[0] == 'm' else date.day:0{width}d}"

    return re.sub(r"y+|m+|d+", date_part, date_format)


def message_date_label(times, date_format):

    # The function that writes dates in the warnings and errors the way the user writes them: in
    # the given `date_format`, as years if the time column holds years, or else as yyyy-mm-dd.
    # (A date other than 1 January is written in full also if the time column holds years.)
    years = pd.api.types.is_numeric_dtype(times) or date_format == "yyyy"

    def date_label(date):
        if years:
            return f"{date.year:04d}" if (date.month, date.day) == (1, 1) else str(date)
        return str(date) if date_format is None else parse_date_to_string_didint(date, date_format)

    return date_label


def to_date(value):

    # A date-like value (datetime.date, datetime.datetime, pandas.Timestamp, numpy.datetime64)
    # as a datetime.date; a time of day is ignored
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[D]").astype(object)
    return value.date() if isinstance(value, datetime.datetime) else value


def to_dates(values):

    # An array of numpy datetimes as a list of datetime.date
    return np.asarray(values).astype("datetime64[D]").astype(object).tolist()


def date_range(data_copy):

    # The first and the last date of the observations, before they were matched to periods
    dates = data_copy["date_71X9yTx"].to_numpy()
    return tuple(to_dates([dates.min(), dates.max()]))


def to_datetimes(dates):

    # Dates (datetime.date) as a numpy datetime array, which pandas stores as a datetime column
    return np.array(list(dates), dtype="datetime64[D]").astype("datetime64[s]")


###########################################################################################
# Section 2: The period grid and the matching of dates to periods                         #
#                                                                                         #
# The analysis runs on a grid of evenly spaced periods from start_date to end_date. Each  #
# observation is matched to the latest grid date at or before its own date, except that   #
# an observation at or after a treatment time that falls between two grid dates is        #
# matched to the later one. Treatment times are matched to the first grid date at or      #
# after them.                                                                             #
###########################################################################################

class Period(NamedTuple):

    # The length of a period: a number of days, weeks, months or years
    value: int
    unit: str     # "day", "week", "month" or "year"

    def __str__(self):
        return f"{self.value} {self.unit}" + ("" if self.value == 1 else "s")

    def after(self, start, count):

        # The date `count` periods after `start`. A day that the month reached does not have
        # (such as February 30) becomes the last day of that month.
        if self.unit in ("day", "week"):
            return start + datetime.timedelta(days=count * self.value * (7 if self.unit == "week" else 1))
        months = start.year * 12 + start.month - 1 + count * self.value * (12 if self.unit == "year" else 1)
        year, month = divmod(months, 12)
        return datetime.date(year, month + 1, min(start.day, calendar.monthrange(year, month + 1)[1]))


def is_month_end(date):
    return date.day == calendar.monthrange(date.year, date.month)[1]


def period_dates(all_times, period, start_date):

    # The function that gives the date of period i (from 0). When every date in the data is the
    # last day of a month and the period is made of months or years, the period dates are last
    # days of months too: 30 June plus six months is 30 December, which would leave 31 December
    # to the next period.
    if period.unit in ("month", "year") and all(is_month_end(date) for date in all_times):
        def period_date(i):
            date = period.after(start_date.replace(day=1), i)
            return date.replace(day=calendar.monthrange(date.year, date.month)[1])
        return period_date
    return lambda i: period.after(start_date, i)


def period_grid(period_date, end_date):

    # The period dates up to end_date
    dates = []
    while True:
        try:
            date = period_date(len(dates))
        except (ValueError, OverflowError):     # beyond the last date that can be represented
            return dates
        if date > end_date:
            return dates
        dates.append(date)


def longest_gap(dates):

    # The largest number of days between consecutive dates
    if len(dates) < 2:
        raise DiDIntError("The data need at least two different dates.")
    return max((later - earlier).days for earlier, later in pairwise(dates))


def perform_date_matching(data_copy, all_times, freq, freq_multiplier, start_date, end_date,
                          treatment_times, treated_regions, date_label=str):

    # Build the period grid (of the given `freq`, or of the longest gap between dates in the data)
    # and match the dates of the observations and the treatment times to it.
    # A region whose treatment time is not within the sample is not a treated region of the
    # analysis and is removed from `treated_regions`, with a warning:
    #   - treated at or before the first date: it is treated throughout, so it has no
    #     pre-treatment period and is not a valid control either. Its observations are removed
    #     from the data.
    #   - treated after the last date: it is untreated throughout and serves as a control.
    # The first and last dates are those of the observations, also when `start_date` and
    # `end_date` leave a wider range. The dates themselves stay in the column date_71X9yTx.

    # Do date matching procedure
    if freq is not None:
        max_dist = longest_gap(all_times)
        period = parse_freq(f"{freq_multiplier} {freq}")
        period_date = period_dates(all_times, period, start_date)
        match_to_these_dates = period_grid(period_date, end_date)
        if len(match_to_these_dates) < 2:
            raise DiDIntError(f"With a period length of {period} there is only one period between {date_label(start_date)} and "
                              f"{date_label(end_date)}.")
        if max_dist > longest_gap(match_to_these_dates):
            warn(f"The specified period length {period} is less than the maximum observed period length ({max_dist} days).")
    else:
        period = get_max_period(all_times)
        period_date = period_dates(all_times, period, start_date)
        match_to_these_dates = period_grid(period_date, end_date)

    # Treatment times outside the sample
    first_date, last_date = all_times[0], all_times[-1]
    already_treated = [t <= first_date for t in treatment_times]
    treated_later = [t > last_date for t in treatment_times]
    if treated_regions is not None:
        if any(already_treated):
            regions = [r for r, already in zip(treated_regions, already_treated) if already]
            warn(f"The following regions are treated at or before the first date of the data used ({date_label(first_date)}), so they "
                 f"have no pre-treatment period and cannot serve as controls. Their observations are dropped: {join(regions)}")
            data_copy = data_copy[~data_copy["region_71X9yTx"].isin(regions)]
        if any(treated_later):
            regions = [r for r, later in zip(treated_regions, treated_later) if later]
            warn(f"The following regions are treated after the last date of the data used ({date_label(last_date)}), so they are "
                 f"untreated throughout and are used as controls: {join(regions)}")
    in_sample = [not (already or later) for already, later in zip(already_treated, treated_later)]
    treatment_times = [t for t, keep in zip(treatment_times, in_sample) if keep]

    # A treatment time after the last date of the grid falls inside the last period. One more
    # period is added after it, which takes the observations from the treatment time on, as the
    # next period does when a treatment time falls inside an earlier period (see match_date).
    if any(t > match_to_these_dates[-1] for t in treatment_times):
        match_to_these_dates.append(period_date(len(match_to_these_dates)))

    # Match each distinct date once, then every observation through the lookup
    distinct, position = np.unique(data_copy["time_71X9yTx"].to_numpy(), return_inverse=True)
    matched = [match_date(t, match_to_these_dates, treatment_times) for t in to_dates(distinct)]
    data_copy = data_copy.assign(date_71X9yTx=data_copy["time_71X9yTx"], time_71X9yTx=to_datetimes(matched)[position])
    if treated_regions is not None:
        treated_regions = [r for r, keep in zip(treated_regions, in_sample) if keep]
    exact_treatment_times = treatment_times
    treatment_times = [match_treatment_time(t, match_to_these_dates) for t in exact_treatment_times]
    if treated_regions is not None:
        warn_shared_treatment_period(data_copy, treated_regions, exact_treatment_times, treatment_times)
    time_to_index = {time: index for index, time in enumerate(match_to_these_dates)}

    return data_copy, treatment_times, treated_regions, match_to_these_dates, time_to_index, period


def start_date_hint(start_date, all_times, period_dates, date_label=str):

    # What to add to a message about ATTs that cannot be computed when the reason can be that the
    # periods, counted from `start_date`, do not line up with the dates in the data. A treatment
    # time then can leave the period before it without data. Empty if they do line up (as they
    # always do without a `start_date`).
    first_date = all_times[0]
    if start_date >= first_date or first_date in period_dates:
        return ""
    return (f"\nThis can be because of 'start_date': the periods start on {date_label(start_date)}, but the first date in the data used "
            f"is {date_label(first_date)}. If a region is treated after a period starts but no later than that period's data, those "
            "data are moved to the next period, which can leave the period before treatment empty. Try leaving out 'start_date', "
            f"or set it to {date_label(first_date)}.")


def warn_shared_treatment_period(data_copy, treated_regions, exact_treatment_times, treatment_times):

    # When two regions are treated at different times within one period, the observations from
    # the earlier of the two times on belong to the next period (see match_date). Those of the
    # region treated later then count as treated from before its own treatment time.
    earliest = {}
    for exact, matched in zip(exact_treatment_times, treatment_times):
        earliest[matched] = min(exact, earliest.get(matched, exact))
    affected = []
    for r, exact, matched in zip(treated_regions, exact_treatment_times, treatment_times):
        if exact > earliest[matched]:
            rows = data_copy[data_copy["region_71X9yTx"] == r]
            before, treated_period = to_datetimes([exact, matched])
            if ((rows["date_71X9yTx"].to_numpy() < before) & (rows["time_71X9yTx"].to_numpy() >= treated_period)).any():
                affected.append(r)
    if affected:
        warn("THE ESTIMATES MAY BE BIASED: the following regions are treated later than another region within the same period, so some "
             f"of their observations from before their treatment count as treated: {join(affected)}. Use a shorter period length "
             "('freq') that keeps these treatment times apart.")


def parse_freq(period_str):
    value, period_type = period_str.split()
    value = int(value)

    if period_type in ("week", "weeks", "weekly"):
        return Period(value, "week")
    if period_type in ("day", "days", "daily"):
        return Period(value, "day")
    if period_type in ("month", "months", "monthly"):
        return Period(value, "month")
    if period_type in ("year", "years", "yearly"):
        return Period(value, "year")
    raise DiDIntError(f"Unsupported period type {period_type}, try day(s), week(s), month(s), or year(s).")


def match_date(t, periods, treatment_times):

    # Find the index of the last period that is at or before t
    i = bisect_right(periods, t) - 1
    if i < 0:
        return periods[0]
    if i == len(periods) - 1:
        return periods[-1]
    current_period, next_period = periods[i], periods[i + 1]
    candidates = [x for x in treatment_times if current_period < x < next_period]
    if not candidates:
        return current_period
    return current_period if t < min(candidates) else next_period


def match_treatment_time(t, periods):
    # The first period at or after the treatment time
    return periods[bisect_left(periods, t)]


def get_max_period(times):

    # The maximum period length found in the data: the largest distance between dates, as a
    # period that is AT LEAST as large as the max gap. This ensures no "empty" periods in the grid.
    days = longest_gap(times)

    if days >= 365:
        # A gap of k whole years is 365k days plus the leap days that fall in it, so it is
        # within a day of 365.2425k. Such a gap is k years; any other gap is rounded up.
        whole_years = round(days / 365.2425)
        if abs(days - 365.2425 * whole_years) < 1:
            return Period(whole_years, "year")
        return Period(math.ceil(days / 365), "year")
    if days >= 28:
        return Period(math.ceil(days / 31), "month")
    if days >= 7:
        return Period(math.ceil(days / 7), "week")
    return Period(days, "day")


def assume_date_format(period):

    # Date format for the output when none was specified: years for yearly periods, full dates otherwise
    return "yyyy" if period.unit == "year" else "yyyy/mm/dd"
