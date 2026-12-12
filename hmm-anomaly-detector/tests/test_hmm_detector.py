"""Unit and integration tests for the HMM anomaly detection pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hmm_detector.config import SENSOR_COLUMNS
from hmm_detector.data import extract_sequences, generate_and_save_datasets
from hmm_detector.detector import (
    HMMAnomalyDetector,
    SlidingWindowStreamDetector,
    extract_contiguous_regions,
)
from hmm_detector.model_selection import count_hmm_parameters, fit_best_gaussian_hmm


def test_count_hmm_parameters():
    # K=3, D=3, full: start=2, trans=6, means=9, cov=3*6=18 -> 35
    assert count_hmm_parameters(3, 3, "full") == 35
    # K=3, D=3, diag: start=2, trans=6, means=9, cov=9 -> 26
    assert count_hmm_parameters(3, 3, "diag") == 26


def test_generate_datasets_structure(tmp_path):
    datasets = generate_and_save_datasets(data_dir=tmp_path, seed=123)
    assert (datasets["normal_train"]["is_anomaly"] == 0).all()
    assert (datasets["normal_val"]["is_anomaly"] == 0).all()
    assert set(datasets["test_stream"]["anomaly_type"].unique()) == {
        "normal",
        "bearing_spike",
        "thermal_drift",
        "erratic_oscillation",
    }
    assert (datasets["normal_train"]["vibration"] > 0).all()


def test_extract_contiguous_regions():
    ts = np.arange(10)
    flags = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0])
    assert extract_contiguous_regions(ts, flags) == [(1, 3), (6, 7)]


def test_end_to_end_detector_and_sliding_window(tmp_path):
    datasets = generate_and_save_datasets(data_dir=tmp_path, seed=42)
    normal_train = datasets["normal_train"]
    test_sequences = datasets["test_sequences"]
    test_stream = datasets["test_stream"]

    X_train, lengths_train, _ = extract_sequences(normal_train, SENSOR_COLUMNS)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    hmm = fit_best_gaussian_hmm(
        X_train=X_train_scaled,
        lengths_train=lengths_train,
        n_states=3,
        covariance_type="full",
        n_init=2,
    )
    detector = HMMAnomalyDetector(
        hmm_model=hmm,
        scaler=scaler,
        feature_cols=SENSOR_COLUMNS,
        window_size=25,
    )
    threshold = detector.calibrate_threshold(normal_train, method="percentile", percentile=1.0)
    assert np.isfinite(threshold)

    _, seq_metrics = detector.evaluate_test_sequences(test_sequences)
    assert seq_metrics["roc_auc"] >= 0.95
    assert seq_metrics["recall"] >= 0.90

    stream_detector = SlidingWindowStreamDetector(detector)
    # Verify incremental step behavior before window fills
    first_obs = test_stream[SENSOR_COLUMNS].iloc[0].to_numpy()
    res0 = stream_detector.step(first_obs, timestamp=0)
    assert res0.window_ready is False
    assert res0.is_anomaly is False

    _, stream_metrics = stream_detector.process_stream(test_stream)
    assert stream_metrics["roc_auc"] >= 0.90
    assert all(ep["detected"] for ep in stream_metrics["episodes"])
