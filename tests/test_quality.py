import numpy as np
import pandas as pd

from src.battery.features import TEMPERATURE_COLUMN
from src.battery.quality import data_quality_table, mask_faulty_temperature, missing_checkpoints


def test_sensor_fault_and_off_setpoint_are_flagged_and_fault_is_masked():
    keys = {"cell": ["Cell1"] * 3, "cycle_number": [0, 100, 200]}
    checkpoints = pd.DataFrame(
        {**keys, "capacity_mAh": [730.0, 720.0, 710.0], "ocv_discharge_capacity_mAh": [737.0, 727.0, 717.0]}
    )
    features = pd.DataFrame({**keys, TEMPERATURE_COLUMN: [40.0, 0.5, 24.0]})
    table = data_quality_table(checkpoints, features)
    assert table[["cycle_number", "issue"]].values.tolist() == [
        [100, "temperature_sensor_fault"],
        [200, "ocv_test_off_setpoint"],
    ]
    masked = mask_faulty_temperature(features)
    assert np.isnan(masked.loc[1, TEMPERATURE_COLUMN]) and masked.loc[2, TEMPERATURE_COLUMN] == 24.0
    assert features.loc[1, TEMPERATURE_COLUMN] == 0.5  # input left unchanged


def test_missing_checkpoints_on_100_cycle_grid_are_listed():
    checkpoints = pd.DataFrame({"cell": ["Cell1"] * 3, "cycle_number": [0, 100, 400]})
    assert missing_checkpoints(checkpoints)["cycle_number"].tolist() == [200, 300]
