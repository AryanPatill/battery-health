import numpy as np
import pandas as pd
import pytest

from src.battery.transfer import cross_curve_loco, decide_charge_rate, decide_rate_control, excess_error_share, resolve

CELLS = ["Cell1", "Cell2", "Cell3", "Cell4"]


def _tables(offset, seed=0):
    rng = np.random.default_rng(seed)
    n = np.arange(30)
    frames = [
        pd.DataFrame(
            {
                "cell": c,
                "cycle_number": n,
                "soh_percent": 100.0 - n,
                "f": 100.0 - n + offset + rng.normal(0, 0.01, n.size),
            }
        )
        for c in CELLS
    ]
    return {("k", 1): pd.concat(frames, ignore_index=True)}


def test_cross_curve_loco_shows_the_offset_between_curve_types():
    same, _ = cross_curve_loco(_tables(0.0), _tables(0.0), ["f"], (0.001,))
    shifted, _ = cross_curve_loco(_tables(0.0), _tables(5.0), ["f"], (0.001,))
    assert abs((same["estimate"] - same["soh_percent"]).mean()) < 0.05
    assert (shifted["estimate"] - shifted["soh_percent"]).mean() == pytest.approx(5.0, abs=0.05)
    assert len(same) == 4 * 30


def test_cross_curve_loco_never_trains_on_the_held_out_cell_or_the_test_curves():
    train, test = _tables(0.0), _tables(1.0, seed=1)
    reference, choices = cross_curve_loco(train, test, ["f"], (0.001, 10.0))
    for cell in CELLS:
        poisoned = {
            k: t.assign(soh_percent=np.where(t["cell"] == cell, 1e6, t["soh_percent"])) for k, t in train.items()
        }
        bad_labels = {k: t.assign(soh_percent=-1e6) for k, t in test.items()}
        again, choices_again = cross_curve_loco(poisoned, bad_labels, ["f"], (0.001, 10.0))
        assert choices_again[cell] == choices[cell]
        np.testing.assert_array_equal(
            again.loc[again["cell"] == cell, "estimate"], reference.loc[reference["cell"] == cell, "estimate"]
        )


def test_excess_error_share():
    n = np.array([10.0, 10.0])
    d = {"sse_w": 1.0 * n, "sse_p": 81.0 * n, "sse_c": 25.0 * n, "n": n}  # RMSE 1, 9, 5
    assert excess_error_share(d) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="no excess error"):
        excess_error_share({**d, "sse_p": 0.5 * n})


def test_verdicts():
    assert decide_charge_rate([True, True]) == "charge rate explains the failure"
    assert decide_charge_rate([False, True]) == "charge rate explains part of the failure"
    assert decide_charge_rate([False, False]) == "not explained by charge rate"
    assert decide_rate_control([True]) == "a rate change alone does not break the model"
    assert decide_rate_control([False]) == "a rate change alone breaks the model"
    r_c = {"name": "R_C", "value": 3.0, "ci": (2.0, 4.0), "threshold": 1.5, "strict": False}
    e = {"name": "E", "value": 0.6, "ci": (0.4, 0.9), "threshold": 0.5, "strict": False}
    result = resolve(decide_charge_rate, [r_c, e])
    assert result["verdict"] == "not explained by charge rate" and result["straddling_criteria"] == ["E"]
    assert not resolve(decide_charge_rate, [r_c, {**e, "ci": (0.55, 0.9)}])["unresolved"]
