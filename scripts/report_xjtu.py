"""Write docs/xjtu_results.md and figures/xjtu_transfer.png from the three XJTU result files. Nothing is fitted here.

.venv/Scripts/python.exe -I scripts/report_xjtu.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.battery import config

USE = {
    "1": "2C charge, 1C discharge",
    "2": "3C charge, 1C discharge",
    "3": "2C charge, changing discharge rates",
    "4": "2C charge, changing rates, partial discharge",
}


def table(header, rows) -> str:
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows),
        ]
    )


def verdict(r: dict) -> str:
    return r["verdict"]["verdict"] + (" (unresolved)" if r["verdict"].get("unresolved") else "")


def transfer_rows(results: dict, prefix: str = "") -> list:
    return [
        [
            prefix + k,
            r["n_cycles"],
            f"{r['pooled']['estimate']['rmse_pp']:.2f}",
            f"{r['pooled']['estimate']['bias_pp']:+.2f}",
            f"{r['pooled']['nested_ridge']['rmse_pp']:.2f}",
            f"{r['pooled']['cycle_number_linear']['rmse_pp']:.2f}",
            f"{r['R']['value']:.2f} ({r['R']['ci'][0]:.2f} to {r['R']['ci'][1]:.2f})",
            verdict(r),
        ]
        for k, r in results.items()
    ]


def relative_section(g: dict) -> list[str]:
    head = ["Trained on -> scored on", *(f"{case} label" for case in g["cases"])]
    cell = lambda r: (
        f"{r['pooled']['estimate']['rmse_pp']:.2f} pp, R {r['R']['value']:.2f} ({r['R']['ci'][0]:.2f} to {r['R']['ci'][1]:.2f}), {verdict(r)}"
    )
    cases = list(g["cases"].values())
    rows = [[p, *(cell(c["pairs"][p]) for c in cases)] for p in cases[0]["pairs"]] + [
        [f"rest->{t}", *(cell(c["mixed"][t]) for c in cases)] for t in "1234"
    ]
    counts = [
        [
            name + " label",
            *(c["counts"].get(v, 0) for v in ("transfers", "partly transfers", "does not transfer")),
            len(c["unresolved"]),
            c["mixed_reading"]["reading"],
        ]
        for name, c in g["cases"].items()
    ]
    return [
        "## Test F (follow-up after the independent review): windows that move with the peak",
        "The same pairs as in test B and the same mixed training as in test D, but with the features of test C: the windows are placed relative to each cell's own first peak. "
        "2a uses the values as they are, 2b the change since the start of life. The reviewer had already run all 12 pairs when the rule was written, and had reported the initial-label pairs and one rated-label pair. Those are a repeat and not a blind test. Only the training on three uses was new to everyone.",
        table(
            [
                "Case",
                "Transfers",
                "Partly",
                "Does not transfer",
                "Unresolved at this sample size (of 12)",
                "Training on three uses",
            ],
            counts,
        ),
        f"**Reading: the placement of the windows is {g['reading']}.** With the moving windows many verdicts are unresolved, so the counts are a rough guide.",
        table(head, rows),
    ]


def markdown(s: dict, f: dict, g: dict) -> str:
    head = [
        "Trained on -> scored on",
        "Cycles",
        "RMSE [pp]",
        "Bias [pp]",
        "Own model [pp]",
        "Counting cycles [pp]",
        "R (95 % interval)",
        "Verdict",
    ]
    a_rows = []
    for label, by_batch in s["test_a"].items():
        for b, r in by_batch.items():
            v = r["verdict"]
            a_rows.append(
                [
                    b,
                    USE[b],
                    label,
                    r["n_cycles"],
                    f"{r['pooled']['nested_ridge']['rmse_pp']:.2f}",
                    f"{r['pooled']['cycle_number_linear']['rmse_pp']:.2f}",
                    f"{v['cells_better']} of {v['n_cells']}",
                    v["verdict"],
                ]
            )
    c_rows = []
    for pair, r in s["test_c"]["sources"].items():
        for variant in ("2a", "2b"):
            q = r[variant]
            c_rows.append(
                [
                    f"{pair} {variant}",
                    q["n_cycles"],
                    f"{q['pooled']['estimate']['rmse_pp']:.2f}",
                    f"{q['pooled']['estimate']['bias_pp']:+.2f}",
                    f"{q['pooled']['nested_ridge']['rmse_pp']:.2f}",
                    f"{q['pooled']['cycle_number_linear']['rmse_pp']:.2f}",
                    f"{q['R']['value']:.2f} ({q['R']['ci'][0]:.2f} to {q['R']['ci'][1]:.2f})",
                    verdict(r) if variant == "2a" else "",
                ]
            )
    rd = f["reading_d"]
    return "\n\n".join(
        [
            "# XJTU results",
            "Generated by `scripts/report_xjtu.py` from `data/processed/xjtu/`. Design, limits and definitions: `docs/xjtu_design.md`. Tests A to C were "
            "fixed before any result. Tests D and E are follow-ups, fixed after A to C were known and before they ran. Test F was added after an independent review. "
            "The designs were committed before the runs; the scripts were committed after them. Errors are in percentage points of state of health (pp).",
            "## Test A: inside one kind of use",
            table(
                [
                    "Batch",
                    "Use",
                    "Label",
                    "Cycles",
                    "Model RMSE [pp]",
                    "Counting cycles [pp]",
                    "Cells improved",
                    "Verdict",
                ],
                a_rows,
            ),
            "The method works in all four batches. With the initial label, batch 1 is worse than with the rated label, and cell 7 alone has an error of "
            + f"{s['test_a']['initial']['1']['per_cell']['nested_ridge']['B1-07']['rmse_pp']:.1f} pp. A likely reason is that the first five capacities, which set the reference, are not equally settled in every cell. That was not tested. The capacity of these cells still rises at the start and peaks between cycle 38 and 91. The first five usable cycles are cycles 2 to 6 in batches 1 and 2, but reach cycle 23 in batch 3 and 31 in batch 4, so 100 % is not the same state in every batch.",
            "## Test B: same cell type, another kind of use",
            "This test uses windows at fixed voltages. Test C uses windows that move with the peak, so the two tables must not be compared line by line. Test F repeats this test with the moving windows.",
            table(head, transfer_rows(s["test_b"])),
            "Headline pairs: 1->2, 1->3 and 1->4. Reading fixed beforehand: test B fails, so a model must be trained on the same use as well as the same cell. **Test F narrows this reading to models with fixed voltage windows.**",
            "## Test C: another cell type",
            "2a is the model as it is, 2b uses only the change since the start of life. The verdict covers both. The windows move with the peak of each cell, unlike in test B.",
            table(head, c_rows),
            "The Oxford model does not transfer to any batch. The CS2 model transfers to batch 1 only when each cell is compared with its own start, and that case is unresolved.",
            "## Test D (follow-up): train on three kinds of use, predict the fourth",
            table(head, transfer_rows(f["test_d"], "rest->")),
            f"Best single-batch model for each target [pp]: {', '.join(f'{t}: {v:.2f}' for t, v in rd['best_single_rmse_pp'].items())}. "
            f"Training on three batches is better in {len(rd['better_than_best_single'])} of 4. The best single model is picked with knowledge of the answer, so it is a hard opponent. **Reading: {rd['reading']}.**",
            "## Test E (follow-up): test B with the rated label",
            table(head, transfer_rows(f["test_e"])),
            f"Headline pairs that transfer: {', '.join(f['headline_pairs_that_transfer_with_rated_label']) or 'none'}. **Reading: {f['reading_e']}.**",
            *relative_section(g),
            "## Limits",
            "- All cells are one type from one laboratory. The effect of cell type, laboratory and tester cannot be separated in test C.\n"
            f"- The health range is narrow ({min(r['label_range_percent'][0] for r in s['test_a']['initial'].values()):.0f} to {max(r['label_range_percent'][1] for r in s['test_a']['initial'].values()):.0f} % of initial), so an RMSE here must not be compared with the Oxford or CS2 values.\n"
            "- **Use and measurement are mixed.** Batch 2 is charged at 3C, the others at 2C. In batch 4 the scored charge starts with about 95 mAh still in the cell and 6 to 10 C warmer than in the other batches (medians). A difference between batches can come from how the cells aged or from how the curve was measured.\n"
            "- Half charges were not tested.\n"
            "- Batches 5 and 6 and life prediction: NOT RUN, for the reasons in the design.",
            "Data: Wang et al. 2024, https://doi.org/10.1038/s41467-024-48779-z, dataset https://doi.org/10.5281/zenodo.10963339 (CC BY 4.0).",
            "",
        ]
    )


def figure(s: dict, f: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    for i, t in enumerate("1234"):
        own, base = (s["test_a"]["initial"][t]["pooled"][n]["rmse_pp"] for n in ("nested_ridge", "cycle_number_linear"))
        single = [r["pooled"]["estimate"]["rmse_pp"] for p, r in s["test_b"].items() if p.endswith("->" + t)]
        named = lambda text: text if i == 0 else None
        ax.scatter([own], [i], marker="o", s=70, color="#0072B2", zorder=3, label=named("trained on the same use"))
        ax.scatter([base], [i], marker="|", s=260, color="#555555", zorder=3, label=named("counting cycles"))
        ax.scatter(
            single, [i] * 3, marker="x", s=60, color="#D55E00", zorder=3, label=named("trained on one other use")
        )
        ax.scatter(
            [f["test_d"][t]["pooled"]["estimate"]["rmse_pp"]],
            [i],
            marker="D",
            s=60,
            facecolor="none",
            edgecolor="#009E73",
            linewidth=2,
            zorder=4,
            label=named("trained on the three other uses"),
        )
    ax.set_yticks(range(4), [f"Batch {t}: {USE[t]}" for t in "1234"])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Error on unseen cells, RMSE [percentage points of health]")
    ax.set_title("Same cell type, other use: XJTU batches 1 to 4")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    s, f, g = (
        json.loads((config.XJTU_PROCESSED_DIR / name).read_text(encoding="utf-8"))
        for name in ("xjtu_summary.json", "xjtu_followup.json", "xjtu_relative.json")
    )
    (config.PROJECT_ROOT / "docs" / "xjtu_results.md").write_text(markdown(s, f, g), encoding="utf-8")
    figure(s, f, config.PROJECT_ROOT / "figures" / "xjtu_transfer.png")
    print("wrote docs/xjtu_results.md and figures/xjtu_transfer.png")


if __name__ == "__main__":
    main()
