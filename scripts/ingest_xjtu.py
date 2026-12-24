"""Read XJTU batches 1 to 4 into data/processed/xjtu/{cycles,charge_curves}.parquet (about 1 minute, 8 processes).

.venv/Scripts/python.exe -I scripts/ingest_xjtu.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import pandas as pd

from src.battery import config
from src.battery.ingest_xjtu import read_cell

EXPECTED_CELLS = {1: 8, 2: 15, 3: 8, 4: 8}


def main() -> None:
    paths = [p for batch in EXPECTED_CELLS for p in sorted((config.XJTU_RAW_DIR / f"Batch-{batch}").glob("*.mat"))]
    if len(paths) != sum(EXPECTED_CELLS.values()):
        raise FileNotFoundError(
            f"{len(paths)} cell files under {config.XJTU_RAW_DIR}, expected {sum(EXPECTED_CELLS.values())}"
        )
    with ProcessPoolExecutor(8) as pool:
        cycles, curves = zip(*pool.map(read_cell, paths))
    cycles, curves = pd.concat(cycles, ignore_index=True), pd.concat(curves, ignore_index=True)
    if (cycles["capacity_mAh"] - cycles["summary_mAh"]).abs().max() > 0.5:
        raise ValueError("the capacity of a cycle differs from the authors' summary")
    full_1c = (cycles["discharge_C"] == 1.0) & ~cycles["description"].str.contains("to 3V")
    cycles["usable"] = full_1c & (cycles["flag"] == "")
    config.XJTU_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cycles.to_parquet(config.XJTU_PROCESSED_DIR / "cycles.parquet", index=False)
    usable = cycles.loc[cycles["usable"], ["cell", "cycle_number"]]
    curves.merge(usable, on=["cell", "cycle_number"]).to_parquet(
        config.XJTU_PROCESSED_DIR / "charge_curves.parquet", index=False
    )
    print(cycles.groupby("batch")["usable"].agg(["size", "sum"]).to_string())
    print("flagged:", cycles.loc[cycles["flag"] != "", ["cell", "cycle_number", "flag"]].to_dict("records"))


if __name__ == "__main__":
    main()
