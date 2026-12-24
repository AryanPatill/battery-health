import numpy as np
import pandas as pd
import pytest

from src.battery.features import FEATURE_COLUMNS
from src.battery.models import evaluate_nested_loco
from src.battery.rul import FoldPrior, evaluate_rul, forecast_grid, power_law_curves
from src.battery.transfer import (
    cell_bootstrap_ci,
    decide_rul_prior,
    decide_soh_transfer,
    pooled_rmse_ratio,
    resolve,
    rul_blocks,
    within_soh_verdict,
    zero_shot,
)

COLUMNS = ["f1", "f2"]


def _table(cells, seed, slope=2.0, label_noise=0.1):
    rng = np.random.default_rng(seed)
    rows = []
    for cell in cells:
        n = np.arange(0, 40)
        soh = 100 - 0.5 * n
        rows.append(
            pd.DataFrame(
                {
                    "cell": cell,
                    "cycle_number": n,
                    "soh_percent": soh + rng.normal(0, label_noise, n.size),
                    "f1": soh / slope + rng.normal(0, 0.2, n.size),
                    "f2": rng.normal(0, 1, n.size),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_zero_shot_uses_no_cs2_label_or_feature_for_the_fit_or_the_choice():
    oxford = {
        ("k", 1): _table(["Cell1", "Cell2", "Cell3", "Cell4"], 0),
        ("k", 2): _table(["Cell1", "Cell2", "Cell3", "Cell4"], 1, 3.0),
    }
    cs2 = {k: _table(["CS2_33", "CS2_34"], 9) for k in oxford}
    predictions, choice = zero_shot(oxford, cs2, COLUMNS, (0.1, 10.0))
    # Labels of the CS2 cells replaced by nonsense: same choice, same predictions.
    poisoned = {k: t.assign(soh_percent=-1e6) for k, t in cs2.items()}
    again, choice_again = zero_shot(oxford, poisoned, COLUMNS, (0.1, 10.0))
    assert choice_again == choice
    np.testing.assert_array_equal(again["estimate"], predictions["estimate"])
    # CS2 features replaced everywhere: the choice still depends on Oxford only.
    scrambled = {k: t.assign(f1=np.random.default_rng(3).normal(size=len(t))) for k, t in cs2.items()}
    assert zero_shot(oxford, scrambled, COLUMNS, (0.1, 10.0))[1] == choice
    leaked = {k: pd.concat([t, cs2[k].iloc[:5]]) for k, t in oxford.items()}
    with pytest.raises(ValueError, match="cells in both"):
        zero_shot(leaked, cs2, COLUMNS, (0.1, 10.0))


def test_nested_loco_held_out_cell_never_reaches_its_own_fold():
    cells = ["CS2_33", "CS2_34", "CS2_35", "CS2_36"]
    base = {
        ("w", 1): _table(cells, 0)
        .rename(columns={"f1": FEATURE_COLUMNS[0], "f2": FEATURE_COLUMNS[1]})
        .assign(**{FEATURE_COLUMNS[2]: 0.0})
    }
    base[("w", 2)] = base[("w", 1)].assign(
        **{FEATURE_COLUMNS[1]: np.random.default_rng(5).normal(size=len(base[("w", 1)]))}
    )
    reference, _, choices = evaluate_nested_loco(base, alphas=(0.1, 10.0))
    for cell in cells:
        # Change the held-out cell's labels (and so its rows' influence on any fit): its own fold must not move.
        perturbed = {
            k: t.assign(soh_percent=np.where(t["cell"] == cell, t["soh_percent"] + 50.0, t["soh_percent"]))
            for k, t in base.items()
        }
        again, _, choices_again = evaluate_nested_loco(perturbed, alphas=(0.1, 10.0))
        assert choices_again[cell] == choices[cell]
        np.testing.assert_allclose(
            again.loc[again["cell"] == cell, "nested_ridge"], reference.loc[reference["cell"] == cell, "nested_ridge"]
        )


def _histories(cells):
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "cell": c,
                    "cycle_number": np.arange(0, 700, 10),
                    "soh_percent": 100 * (1 - (0.002 + 0.0005 * i) * np.arange(0, 700, 10) ** 0.75),
                }
            )
            for i, c in enumerate(cells)
        ],
        ignore_index=True,
    )


def test_rul_prior_is_fitted_on_training_cells_only():
    cells = ["CS2_33", "CS2_34", "CS2_35", "CS2_8"]
    seen = []

    def spy(train, horizon):
        seen.append(set(train["cell"]))
        return FoldPrior(0.75, 0.05, 0.0, 0.0, None)

    rows, _ = evaluate_rul(
        _histories(cells),
        horizons_cycles=(100, 200),
        thresholds_percent=(80.0,),
        n_draws=50,
        models={"power_law_prior": power_law_curves},
        grid=forecast_grid(5, 3000),
        fit_prior=spy,
    )
    held_out = sorted(cells)
    assert len(seen) == 2 * len(cells)
    for i, train in enumerate(seen):
        assert train == set(cells) - {held_out[i // 2]}
    assert {r["cell"] for r in rows} == set(cells)


def test_rul_blocks_coordinate_and_floor_cut():
    kept = pd.DataFrame(
        {
            "cell": "c",
            "cycle_number": np.arange(1, 41),
            "soh": np.r_[np.full(10, 100.0), np.full(10, 90.0), np.full(10, 55.0), np.full(10, 70.0)],
        }
    )
    blocks = rul_blocks(kept, "soh", "soh")
    assert blocks["cycle_number"].tolist() == [0, 10]  # block 2 is below 60 %, so it and later blocks go
    assert blocks["soh_percent"].tolist() == [100.0, 90.0]
    with pytest.raises(ValueError, match="block 0"):
        rul_blocks(kept[kept["cycle_number"] > 10], "soh", "soh")


def _criterion(name, value, ci, threshold, strict=False):
    return {"name": name, "value": value, "ci": ci, "threshold": threshold, "strict": strict}


def test_soh_transfer_verdicts_and_unresolved():
    def verdict(r2a, r2b, base):
        return resolve(
            decide_soh_transfer,
            [_criterion("R_2a", *r2a, 1.5), _criterion("R_2b", *r2b, 1.5), _criterion("base", *base, 1.0, strict=True)],
        )

    clear = verdict((1.2, (1.1, 1.3)), (1.1, (1.0, 1.2)), (0.5, (0.4, 0.6)))
    assert clear["verdict"] == "transfers" and not clear["unresolved"]
    edge = verdict((1.4, (1.2, 1.7)), (3.0, (2.5, 3.5)), (2.0, (1.8, 2.2)))
    assert edge["verdict"] == "transfers" and edge["unresolved"] and edge["straddling_criteria"] == ["R_2a"]
    partly = verdict((2.0, (1.8, 2.5)), (1.3, (1.2, 1.4)), (1.1, (0.9, 1.3)))
    # The baseline straddles 1, but 2b already passes, so the verdict cannot move: resolved.
    assert partly["verdict"] == "partly transfers" and not partly["unresolved"]
    assert verdict((2.0, (1.8, 2.5)), (2.0, (1.8, 2.4)), (0.8, (0.7, 0.9)))["verdict"] == "partly transfers"
    no = verdict((2.0, (1.8, 2.4)), (1.9, (1.4, 2.5)), (1.5, (1.3, 1.8)))
    assert no["verdict"] == "does not transfer" and no["unresolved"] and no["straddling_criteria"] == ["R_2b"]
    assert (
        verdict((np.nan, (np.nan, np.nan)), (np.nan, (np.nan, np.nan)), (np.nan, (np.nan, np.nan)))["verdict"]
        == "does not transfer"
    )


def test_rul_prior_verdicts():
    assert decide_rul_prior([True, True, True, False, False, False]) == "transfers"
    assert decide_rul_prior([True, False, False, False, False, False]) == "partly transfers"
    assert decide_rul_prior([False, False, False, True, True, True]) == "partly transfers"
    assert decide_rul_prior([False, False, False, True, True, False]) == "does not transfer"
    criteria = [
        _criterion(f"R{h}", v, c, 1.25)
        for h, v, c in ((1, 1.1, (0.9, 1.2)), (2, 1.2, (1.0, 1.4)), (3, 1.0, (0.8, 1.1)))
    ]
    criteria += [_criterion(f"L{h}", 0.5, (0.4, 0.6), 1.0, strict=True) for h in (1, 2, 3)]
    result = resolve(decide_rul_prior, criteria)
    assert result["verdict"] == "transfers" and result["unresolved"] and result["straddling_criteria"] == ["R2"]


def test_within_verdict_needs_pooled_and_five_of_six_cells():
    cells = [f"c{i}" for i in range(6)]
    base = dict.fromkeys(cells, 2.0)
    five = within_soh_verdict({**dict.fromkeys(cells[:5], 1.0), "c5": 3.0}, base, 1.5, 2.0)
    assert five["verdict"] == "works" and five["cells_better"] == 5
    assert five["sign_test_p_one_sided"] == pytest.approx(7 / 64)
    assert (
        within_soh_verdict({**dict.fromkeys(cells[:4], 1.0), "c4": 3.0, "c5": 3.0}, base, 1.5, 2.0)["verdict"]
        == "does not work"
    )
    assert within_soh_verdict(dict.fromkeys(cells, 1.0), base, 2.5, 2.0)["verdict"] == "does not work"


def test_cell_bootstrap_is_paired_and_exact_for_equal_models():
    arrays = {
        "sse_num": np.array([1.0, 4.0, 9.0]),
        "sse_den": np.array([1.0, 4.0, 9.0]),
        "n_num": np.ones(3),
        "n_den": np.ones(3),
    }
    assert cell_bootstrap_ci(pooled_rmse_ratio, arrays) == pytest.approx((1.0, 1.0))
    doubled = {**arrays, "sse_num": 4 * arrays["sse_den"]}
    assert cell_bootstrap_ci(pooled_rmse_ratio, doubled) == pytest.approx((2.0, 2.0))
