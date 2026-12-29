"""Results of the Julia package DiDInt.jl v0.12.0, reproduced to a relative tolerance of 1e-8 (data/julia_reference.json).

Each case has the arguments of a call, the tables it returns in Julia, its warnings or error, and the alternative treatment
assignments that Julia's randomization inference used. The two packages draw different random numbers, so Julia's draws are
passed to the package here: then the p-values must be the same too."""

import datetime
import json
import re

import numpy as np
import pandas as pd
import pytest
from helpers import DATA, close, didint, didint_plot, engine, warnings

from didintpy import DiDIntError, DiDIntWarning

REFERENCE = json.loads((DATA / "julia_reference.json").read_text(encoding="utf-8"))
FUNCTIONS = {"didint": didint, "didint_plot": didint_plot}

# Names of types and values in Julia's messages, and their Python counterparts
WORDS = {"String": "string", "Int64": "integer", "nothing": "None", "true": "True", "false": "False"}


def argument(value):
    if isinstance(value, dict) and set(value) == {"date"}:
        return datetime.date.fromisoformat(value["date"])
    return [argument(item) for item in value] if isinstance(value, list) else value


def spaced(text):
    return re.sub(r"\s+", " ", text).strip()


def julia_text(text):
    return spaced(re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda match: WORDS[match[0]], text))


def pass_draws(monkeypatch, draws):
    periods = [datetime.date.fromisoformat(p).toordinal() if isinstance(p, str) else p for p in draws["periods"]]
    L = np.array([[periods[int(code)] for code in row] for row in draws["L"]])
    P = np.array([[int(code) for code in row] for row in draws["P"]])
    own_draws = engine.ri_assignment_draws

    def assignments(L_observed, P_observed, nperm, rng):
        # (the observed assignment is the first row)
        assert (L_observed == L[0]).all() and (P_observed == P[0]).all()
        own_L, own_P, exact = own_draws(L_observed, P_observed, nperm, rng)
        assert len(own_L) == len(L) - 1
        if exact:
            assert set(map(tuple, np.hstack([own_L, own_P]).tolist())) == set(map(tuple, np.hstack([L[1:], P[1:]]).tolist()))
        return L[1:], P[1:], exact

    monkeypatch.setattr(engine, "ri_assignment_draws", assignments)
    if draws["picks"] is not None:
        picks = np.array([[int(pick) for pick in row.split()] for row in draws["picks"]])
        monkeypatch.setattr(engine, "draw_stand_ins", lambda L, has_att, cohorts, rng: picks)


def same_column(ours, julia):
    """Whether a column equals Julia's, with missing values and NaN in the same places and not confused."""
    ours = list(ours)
    if [value is pd.NA or value is pd.NaT for value in ours] != [value in ("missing", "nothing") for value in julia]:
        return False
    pairs = [(x, y) for x, y in zip(ours, julia) if y not in ("missing", "nothing")]
    if any(isinstance(y, str) and y != "NaN" for _, y in pairs):
        return all((x.date().isoformat() if isinstance(x, pd.Timestamp) else x) == y for x, y in pairs)
    return close([x for x, _ in pairs], [float(y) for _, y in pairs], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["id"])
def test_case(case, monkeypatch):
    data = pd.read_csv(DATA / f"{case['dataset']}.csv")
    if "draws" in case:
        pass_draws(monkeypatch, REFERENCE["draws"][case["draws"]])
    kwargs = {name: argument(value) for name, value in case["arguments"].items()}

    def call():
        return FUNCTIONS[case["function"]](case["outcome"], case["region"], case["time"], data, **kwargs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if "error" in case:
            with pytest.raises(DiDIntError) as error:
                call()
            assert spaced(str(error.value)) == julia_text(case["error"][0])
            return
        result = call()
    messages = [spaced(str(w.message)) for w in caught if issubclass(w.category, DiDIntWarning)]
    assert messages == [julia_text(text) for text in case.get("warnings", [])]
    for name, columns in case["tables"].items():
        ours = getattr(result, name)
        assert name == "att_rt" or list(ours) == list(columns)
        for column, values in columns.items():
            assert same_column(ours[column], values), f"{name}.{column}"
