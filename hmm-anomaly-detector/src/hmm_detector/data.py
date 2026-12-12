"""Simulated multi-channel industrial sensor dataset generator and loader.

Generates realistic sequential sensor data (`vibration`, `temperature`, `acoustic`)
from a machine cycling through 3 normal operating regimes:
    - State 0 (Idle / Standby)
    - State 1 (Ramp / Spin-Up)
    - State 2 (Peak Machining Load)

Injects realistic anomaly modes into test datasets:
    1. Bearing wear vibration spike (distributional shift + cross-sensor decoupling)
    2. Thermal runaway drift (gradual temperature drift above normal operating envelope)
    3. Erratic transition / control oscillation (observations stay within global bounds
       but violate normal temporal transition dynamics, demonstrating why HMMs beat
       static threshold rules)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from hmm_detector.config import DATA_DIR, RANDOM_STATE, SENSOR_COLUMNS

# True underlying normal operating regime parameters (used strictly for simulation)
_REGIME_NAMES = {0: "Idle", 1: "Ramp", 2: "PeakLoad"}

_START_PROBS = np.array([0.60, 0.30, 0.10])

_TRANSITION_MATRIX = np.array(
    [
        [0.85, 0.14, 0.01],  # Idle -> mostly Idle or Ramp
        [0.05, 0.78, 0.17],  # Ramp -> mostly Ramp or PeakLoad
        [0.06, 0.04, 0.90],  # PeakLoad -> mostly PeakLoad or Idle/Ramp
    ]
)

_MEANS = np.array(
    [
        [0.25, 42.0, 32.0],  # Idle: low vibration, cool temp, quiet acoustic
        [0.75, 55.0, 52.0],  # Ramp: moderate vibration, warming, rising acoustic
        [1.25, 68.0, 70.0],  # PeakLoad: higher vibration, warm temp, loud acoustic
    ]
)

_COVARIANCES = np.array(
    [
        [[0.008, 0.03, 0.04], [0.03, 1.50, 0.40], [0.04, 0.40, 2.00]],
        [[0.015, 0.05, 0.08], [0.05, 2.00, 0.60], [0.08, 0.60, 2.50]],
        [[0.020, 0.06, 0.10], [0.06, 2.20, 0.80], [0.10, 0.80, 3.00]],
    ]
)


def simulate_normal_sequence(
    n_steps: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate a single normal operating sensor sequence from the 3-regime process."""
    states = np.empty(n_steps, dtype=int)
    observations = np.empty((n_steps, len(SENSOR_COLUMNS)), dtype=float)

    states[0] = rng.choice(3, p=_START_PROBS)
    observations[0] = rng.multivariate_normal(_MEANS[states[0]], _COVARIANCES[states[0]])

    for t in range(1, n_steps):
        states[t] = rng.choice(3, p=_TRANSITION_MATRIX[states[t - 1]])
        observations[t] = rng.multivariate_normal(_MEANS[states[t]], _COVARIANCES[states[t]])

    # Enforce physical non-negativity for vibration & acoustic
    observations[:, 0] = np.clip(observations[:, 0], 0.02, None)
    observations[:, 2] = np.clip(observations[:, 2], 10.0, None)

    df = pd.DataFrame(observations, columns=SENSOR_COLUMNS)
    df["true_state"] = states
    df["true_regime"] = [ _REGIME_NAMES[s] for s in states ]
    df["is_anomaly"] = 0
    df["anomaly_type"] = "normal"
    return df


def _inject_anomalies(
    df: pd.DataFrame,
    rng: np.random.Generator,
    episodes: list[tuple[int, int, str]],
) -> pd.DataFrame:
    """Inject labeled anomaly intervals into a simulated normal sensor dataframe."""
    out = df.copy()
    for start, end, kind in episodes:
        length = end - start
        if kind == "bearing_spike":
            # Sharp vibration & acoustic burst while temperature remains near normal
            out.loc[start : end - 1, "vibration"] += rng.uniform(0.95, 1.45, size=length)
            out.loc[start : end - 1, "acoustic"] += rng.uniform(14.0, 22.0, size=length)
        elif kind == "thermal_drift":
            # Progressive overheating drift decoupled from vibration
            ramp = np.linspace(6.0, 22.0, length) + rng.normal(0.0, 1.0, size=length)
            out.loc[start : end - 1, "temperature"] += ramp
            out.loc[start : end - 1, "vibration"] += rng.normal(0.15, 0.08, size=length)
        elif kind == "erratic_oscillation":
            # Values stay within normal global min/max bounds, but jump rapidly
            # between Idle-like vibration and PeakLoad-like temperature/acoustic
            # (violating temporal state transition & cross-channel structure)
            for idx in range(start, end):
                if idx % 2 == 0:
                    out.loc[idx, "vibration"] = 0.25 + rng.normal(0, 0.05)
                    out.loc[idx, "temperature"] = 68.0 + rng.normal(0, 1.0)
                    out.loc[idx, "acoustic"] = 33.0 + rng.normal(0, 1.0)
                else:
                    out.loc[idx, "vibration"] = 1.25 + rng.normal(0, 0.05)
                    out.loc[idx, "temperature"] = 42.0 + rng.normal(0, 1.0)
                    out.loc[idx, "acoustic"] = 70.0 + rng.normal(0, 1.0)
        else:
            raise ValueError(f"Unknown anomaly kind: {kind}")

        out.loc[start : end - 1, "is_anomaly"] = 1
        out.loc[start : end - 1, "anomaly_type"] = kind

    return out


def generate_and_save_datasets(
    data_dir: Path | str = DATA_DIR,
    seed: int = RANDOM_STATE,
) -> Dict[str, pd.DataFrame]:
    """Generate and persist normal train/val sequences, test sequences, and test stream."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Normal training sequences (30 sequences x 120 timesteps = 3,600 samples)
    train_parts = []
    for seq_id in range(30):
        seq = simulate_normal_sequence(120, rng)
        seq.insert(0, "sequence_id", seq_id)
        seq.insert(1, "timestep", np.arange(len(seq)))
        train_parts.append(seq)
    normal_train = pd.concat(train_parts, ignore_index=True)

    # 2. Normal validation sequences for unbiased model selection (10 sequences x 120 = 1,200)
    val_parts = []
    for seq_id in range(10):
        seq = simulate_normal_sequence(120, rng)
        seq.insert(0, "sequence_id", seq_id)
        seq.insert(1, "timestep", np.arange(len(seq)))
        val_parts.append(seq)
    normal_val = pd.concat(val_parts, ignore_index=True)

    # 3. Discrete test sequences (20 normal + 15 anomalous sequences of length 50)
    test_seq_parts = []
    anomaly_kinds = ["bearing_spike", "thermal_drift", "erratic_oscillation"]
    for seq_id in range(35):
        seq = simulate_normal_sequence(50, rng)
        if seq_id >= 20:
            kind = anomaly_kinds[(seq_id - 20) % len(anomaly_kinds)]
            seq = _inject_anomalies(seq, rng, [(10, 40, kind)])
            seq["sequence_is_anomaly"] = 1
        else:
            seq["sequence_is_anomaly"] = 0
        seq.insert(0, "sequence_id", seq_id)
        seq.insert(1, "timestep", np.arange(len(seq)))
        test_seq_parts.append(seq)
    test_sequences = pd.concat(test_seq_parts, ignore_index=True)

    # 4. Continuous real-time test stream (1,200 timesteps with 3 anomaly episodes)
    stream = simulate_normal_sequence(1200, rng)
    stream.insert(0, "timestamp", np.arange(len(stream)))
    stream = _inject_anomalies(
        stream,
        rng,
        episodes=[
            (240, 310, "bearing_spike"),
            (580, 670, "thermal_drift"),
            (920, 1000, "erratic_oscillation"),
        ],
    )

    normal_train.to_csv(out_dir / "normal_train.csv", index=False)
    normal_val.to_csv(out_dir / "normal_val.csv", index=False)
    test_sequences.to_csv(out_dir / "test_sequences.csv", index=False)
    stream.to_csv(out_dir / "test_stream.csv", index=False)

    return {
        "normal_train": normal_train,
        "normal_val": normal_val,
        "test_sequences": test_sequences,
        "test_stream": stream,
    }


def load_datasets(data_dir: Path | str = DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load sensor datasets from disk, generating them first if missing."""
    out_dir = Path(data_dir)
    required = ["normal_train.csv", "normal_val.csv", "test_sequences.csv", "test_stream.csv"]
    if not all((out_dir / f).exists() for f in required):
        return generate_and_save_datasets(out_dir)

    return {
        "normal_train": pd.read_csv(out_dir / "normal_train.csv"),
        "normal_val": pd.read_csv(out_dir / "normal_val.csv"),
        "test_sequences": pd.read_csv(out_dir / "test_sequences.csv"),
        "test_stream": pd.read_csv(out_dir / "test_stream.csv"),
    }


def extract_sequences(
    df: pd.DataFrame,
    feature_cols: list[str] = SENSOR_COLUMNS,
) -> Tuple[np.ndarray, list[int], list[int]]:
    """Convert grouped sequence dataframe into stacked array + lengths for hmmlearn."""
    arrays = []
    lengths = []
    seq_ids = []
    for seq_id, group in df.groupby("sequence_id", sort=True):
        ordered = group.sort_values("timestep")
        arrays.append(ordered[feature_cols].to_numpy(dtype=float))
        lengths.append(len(ordered))
        seq_ids.append(int(seq_id))
    return np.vstack(arrays), lengths, seq_ids
