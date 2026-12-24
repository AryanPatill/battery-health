"""The demo build must stop when a sentence on the page stops being true."""

import copy

import pytest

from scripts.build_demo import check

GOOD = {
    "rmse": {"model": 0.9, "baseline": 2.2},
    "rmse_by_cell": {"A": {"model": 2.0}, "B": {"model": 1.5}, "C": {"model": 0.5}, "D": {"model": 0.5}},
    "cells": [{"cell": c, "cycle": [0] * 50} for c in "ABCD"],
    "rul_mae": [
        {"history": h, "method": m, "horizon_cycles": n, "mae_cycles": 500 if m == "power_law_prior" else 900}
        for h in ("measured", "estimated")
        for m in ("power_law_prior", "linear_extrapolation")
        for n in (1000, 2000, 3000)
    ],
    "transfer": {
        "own": 1.7,
        "baseline": 3.4,
        "from_oxford": 8.1,
        "rate_matched": 9.9,
        "verdict_own": "works",
        "verdict_from_oxford": "does not transfer",
        "verdict_rate": "not explained by charge rate",
    },
    "uses": [
        {
            "works": "works",
            "other": [
                {"fixed": {"rmse": 9.0}, "moving": {"rmse": 3.0}},
                {"fixed": {"rmse": 5.0}, "moving": {"rmse": 4.0}},
            ],
        }
        for _ in range(4)
    ],
    "failing_pairs": {"fixed": [10, 10], "moving": [5, 8, 4, 7], "pairs": 12},
}


def test_true_sentences_pass():
    check(GOOD)


@pytest.mark.parametrize(
    ("path", "value", "claim"),
    [
        (("rmse", "model"), 1.2, "more than halves"),
        (("rmse_by_cell", "C", "model"), 5.0, None),
        (("rmse_by_cell",), {c: {"model": 1.0} for c in "ABCD"}, "two cells"),
        (("rul_mae", 0, "mae_cycles"), 950, "beats the straight line"),
        (("rul_mae", 8, "mae_cycles"), 400, "does not improve"),
        (("transfer", "own"), 4.0, "works on the second"),
        (("transfer", "from_oxford"), 3.0, "does not transfer"),
        (("transfer", "rate_matched"), 2.0, "charging speed"),
        (("uses", 2, "works"), "does not work", "works for every use"),
        (("failing_pairs", "fixed"), [6, 6], "another use fails"),
        (("failing_pairs", "moving"), [5, 10, 4, 7], "fewer failures"),
        (("failing_pairs", "moving"), [5, 8, 0, 7], "never none"),
        (("uses", 3, "other", 1, "moving", "rmse"), 5.0, "largest error"),
    ],
)
def test_false_sentence_stops_the_build(path, value, claim):
    data = copy.deepcopy(GOOD)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    if claim is None:
        check(data)  # another cell may hold the error; the page names the two worst from the data
        return
    with pytest.raises(ValueError, match=claim):
        check(data)
