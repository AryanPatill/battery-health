"""Verdict rules of docs/xjtu_design.md, on made-up numbers."""

import pandas as pd
import pytest

from scripts.run_xjtu_followup import leave_one_batch_out_rmse, read_d
from scripts.run_xjtu_relative import reading
from scripts.run_xjtu_tests import decide_pair


@pytest.mark.parametrize(
    ("passed", "verdict"),
    [
        ([True, True], "transfers"),
        ([True, False], "transfers"),
        ([False, True], "partly transfers"),
        ([False, False], "does not transfer"),
    ],
)
def test_pair_verdict(passed, verdict):
    assert decide_pair(passed) == verdict


def d(rmse, verdict="does not transfer"):
    return {
        t: {"pooled": {"estimate": {"rmse_pp": r}}, "verdict": {"verdict": verdict}} for t, r in zip((1, 2, 3, 4), rmse)
    }


SINGLE = {
    f"{a}->{b}": {"pooled": {"estimate": {"rmse_pp": 2.0 + a}}} for a in (1, 2, 3, 4) for b in (1, 2, 3, 4) if a != b
}


def test_reading_of_mixed_training():
    # the best single-batch model has 4.0 pp for target 1 and 3.0 pp for the others
    assert read_d(d([1, 1, 1, 1], "transfers"), SINGLE)["reading"] == "variety repairs it"
    assert read_d(d([3.9, 2.9, 2.9, 9]), SINGLE)["reading"] == "variety helps"
    assert read_d(d([3.9, 2.9, 3.1, 9]), SINGLE)["reading"] == "variety does not help"


def test_leaving_out_a_batch_never_trains_on_it():
    # batch 2 follows the opposite rule; a model that had seen it could not be this wrong on it
    a = pd.DataFrame({"batch": 1, "x": range(20)}).assign(soh_percent=lambda t: 80 + t["x"])
    b = pd.DataFrame({"batch": 2, "x": range(20)}).assign(soh_percent=lambda t: 100 - t["x"])
    table = pd.concat([a, b], ignore_index=True)
    table = table.assign(window_charge_mAh=table["x"], ic_peak_height_mAh_per_V=0.0, ic_peak_voltage_V=0.0)
    own = float(((99 - table["x"][:20]) - table["soh_percent"][:20]).pow(2).mean() ** 0.5)
    assert leave_one_batch_out_rmse(table, 1e-6) > 0.9 * own


def test_reading_of_the_moving_windows():
    # pairs that do not transfer, in the four cases; the limit is 6 of 12
    assert reading([6, 5, 4, 0]) == "a main cause"
    assert reading([5, 4, 7, 9]) == "a part of the cause, depending on the choices"
    assert reading([7, 7, 10, 12]) == "not the cause"
