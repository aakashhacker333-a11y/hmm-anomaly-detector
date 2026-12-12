"""HMM anomaly threshold calibration, sequence scoring, and real-time sliding window detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from hmm_detector.config import (
    SENSOR_COLUMNS,
    THRESHOLD_PERCENTILE,
    THRESHOLD_Z_SIGMA,
    WINDOW_SIZE,
)


@dataclass
class StreamStepResult:
    """Real-time detection result for a single incoming sensor reading."""

    timestamp: int
    window_ready: bool
    log_likelihood_per_step: Optional[float]
    is_anomaly: bool
    decoded_state: Optional[int]


class HMMAnomalyDetector:
    """Wraps fitted StandardScaler, GaussianHMM, and likelihood threshold calibration."""

    def __init__(
        self,
        hmm_model: GaussianHMM,
        scaler: StandardScaler,
        feature_cols: List[str] = SENSOR_COLUMNS,
        window_size: int = WINDOW_SIZE,
    ) -> None:
        self.hmm_model = hmm_model
        self.scaler = scaler
        self.feature_cols = list(feature_cols)
        self.window_size = int(window_size)
        self.threshold: float = 0.0
        self.threshold_stats: Dict[str, float] = {}
        self.train_window_lls: np.ndarray = np.array([], dtype=float)

    def score_window(self, window_values: np.ndarray) -> float:
        """Compute length-normalized log-likelihood for a single sequence/window."""
        scaled = self.scaler.transform(window_values)
        return float(self.hmm_model.score(scaled) / len(scaled))

    def decode_states(self, sequence_values: np.ndarray) -> np.ndarray:
        """Run Viterbi decoding to infer the most likely hidden operating regime."""
        scaled = self.scaler.transform(sequence_values)
        return self.hmm_model.predict(scaled)

    def calibrate_threshold(
        self,
        normal_train_df: pd.DataFrame,
        method: str = "percentile",
        percentile: float = THRESHOLD_PERCENTILE,
        z_sigma: float = THRESHOLD_Z_SIGMA,
    ) -> float:
        """Estimate anomaly threshold from sliding-window log-likelihoods on normal training data."""
        window_lls: List[float] = []

        for _, group in normal_train_df.groupby("sequence_id", sort=True):
            ordered = group.sort_values("timestep")
            values = ordered[self.feature_cols].to_numpy(dtype=float)
            scaled = self.scaler.transform(values)

            if len(scaled) < self.window_size:
                window_lls.append(float(self.hmm_model.score(scaled) / len(scaled)))
                continue

            for start in range(0, len(scaled) - self.window_size + 1):
                win = scaled[start : start + self.window_size]
                window_lls.append(float(self.hmm_model.score(win) / self.window_size))

        arr = np.asarray(window_lls, dtype=float)
        self.train_window_lls = arr

        mean_ll = float(np.mean(arr))
        std_ll = float(np.std(arr))
        p1_ll = float(np.percentile(arr, percentile))
        p5_ll = float(np.percentile(arr, 5.0))
        z_ll = float(mean_ll - z_sigma * std_ll)

        if method == "percentile":
            chosen = p1_ll
        elif method == "zscore":
            chosen = z_ll
        else:
            raise ValueError(f"Unknown threshold method: {method}")

        self.threshold = round(chosen, 5)
        self.threshold_stats = {
            "method": method,
            "percentile": float(percentile),
            "z_sigma": float(z_sigma),
            "n_train_windows": int(len(arr)),
            "train_ll_mean": round(mean_ll, 5),
            "train_ll_std": round(std_ll, 5),
            "train_ll_min": round(float(np.min(arr)), 5),
            "train_ll_p1": round(p1_ll, 5),
            "train_ll_p5": round(p5_ll, 5),
            "train_ll_zscore": round(z_ll, 5),
            "selected_threshold": self.threshold,
        }
        return self.threshold

    def evaluate_test_sequences(
        self,
        test_sequences_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Score each discrete sequence in test_sequences.csv and evaluate classification metrics."""
        rows = []
        for seq_id, group in test_sequences_df.groupby("sequence_id", sort=True):
            ordered = group.sort_values("timestep")
            values = ordered[self.feature_cols].to_numpy(dtype=float)
            ll_per_step = self.score_window(values)
            y_true = int(ordered["sequence_is_anomaly"].iloc[0])
            anomaly_types = [t for t in ordered["anomaly_type"].unique() if t != "normal"]
            rows.append(
                {
                    "sequence_id": int(seq_id),
                    "length": int(len(ordered)),
                    "log_likelihood_per_step": round(ll_per_step, 5),
                    "y_true": y_true,
                    "y_pred": int(ll_per_step < self.threshold),
                    "anomaly_type": anomaly_types[0] if anomaly_types else "normal",
                }
            )

        seq_results = pd.DataFrame(rows)
        y_true_arr = seq_results["y_true"].to_numpy()
        y_pred_arr = seq_results["y_pred"].to_numpy()
        anomaly_scores = -seq_results["log_likelihood_per_step"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
        metrics = {
            "n_sequences": int(len(seq_results)),
            "roc_auc": round(float(roc_auc_score(y_true_arr, anomaly_scores)), 4),
            "pr_auc": round(float(average_precision_score(y_true_arr, anomaly_scores)), 4),
            "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
        return seq_results, metrics


class SlidingWindowStreamDetector:
    """Real-time sliding window detector for continuous sensor streams."""

    def __init__(self, detector: HMMAnomalyDetector) -> None:
        self.detector = detector
        self.window_size = detector.window_size
        self.buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        """Clear internal sliding window buffer."""
        self.buffer.clear()

    def step(self, observation: np.ndarray | List[float], timestamp: int) -> StreamStepResult:
        """Ingest a single sensor reading and evaluate the active sliding window."""
        obs = np.asarray(observation, dtype=float)
        self.buffer.append(obs)

        if len(self.buffer) < self.window_size:
            return StreamStepResult(
                timestamp=int(timestamp),
                window_ready=False,
                log_likelihood_per_step=None,
                is_anomaly=False,
                decoded_state=None,
            )

        window_arr = np.vstack(self.buffer)
        ll = self.detector.score_window(window_arr)
        states = self.detector.decode_states(window_arr)
        return StreamStepResult(
            timestamp=int(timestamp),
            window_ready=True,
            log_likelihood_per_step=round(ll, 5),
            is_anomaly=bool(ll < self.detector.threshold),
            decoded_state=int(states[-1]),
        )

    def process_stream(self, stream_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Process an entire continuous stream sequentially via real-time sliding windows."""
        self.reset()
        ordered = stream_df.sort_values("timestamp").reset_index(drop=True)
        values = ordered[self.detector.feature_cols].to_numpy(dtype=float)
        timestamps = ordered["timestamp"].to_numpy(dtype=int)

        step_records = []
        for ts, obs in zip(timestamps, values):
            res = self.step(obs, int(ts))
            step_records.append(
                {
                    "timestamp": res.timestamp,
                    "window_ready": res.window_ready,
                    "log_likelihood_per_step": res.log_likelihood_per_step,
                    "pred_anomaly": int(res.is_anomaly),
                    "decoded_state": res.decoded_state,
                }
            )

        pred_df = pd.DataFrame(step_records)
        merged = pd.concat([ordered, pred_df.drop(columns=["timestamp"])], axis=1)

        # Evaluate only on timesteps where the sliding window is full
        eval_df = merged[merged["window_ready"]].copy()
        y_true = eval_df["is_anomaly"].to_numpy(dtype=int)
        y_pred = eval_df["pred_anomaly"].to_numpy(dtype=int)
        anomaly_scores = -eval_df["log_likelihood_per_step"].to_numpy(dtype=float)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)

        # Extract contiguous predicted anomaly intervals
        detected_regions = extract_contiguous_regions(
            merged["timestamp"].to_numpy(dtype=int),
            merged["pred_anomaly"].to_numpy(dtype=int),
        )
        true_regions = extract_contiguous_regions(
            merged["timestamp"].to_numpy(dtype=int),
            merged["is_anomaly"].to_numpy(dtype=int),
        )

        # Episode-level recall & detection latency
        episode_details = []
        for t_start, t_end in true_regions:
            ep_slice = merged[(merged["timestamp"] >= t_start) & (merged["timestamp"] <= t_end)]
            ep_kind = str(ep_slice["anomaly_type"].iloc[0])
            flagged_ts = ep_slice.loc[ep_slice["pred_anomaly"] == 1, "timestamp"]
            detected = len(flagged_ts) > 0
            latency = int(flagged_ts.iloc[0] - t_start) if detected else None
            episode_details.append(
                {
                    "anomaly_type": ep_kind,
                    "true_start": int(t_start),
                    "true_end": int(t_end),
                    "detected": detected,
                    "detection_latency_steps": latency,
                    "coverage_rate": round(float(ep_slice["pred_anomaly"].mean()), 4),
                }
            )

        metrics = {
            "total_timesteps": int(len(merged)),
            "evaluated_timesteps": int(len(eval_df)),
            "window_size": int(self.window_size),
            "threshold": float(self.detector.threshold),
            "roc_auc": round(float(roc_auc_score(y_true, anomaly_scores)), 4),
            "pr_auc": round(float(average_precision_score(y_true, anomaly_scores)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "false_positive_rate": round(float(fpr), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "detected_regions": detected_regions,
            "true_regions": true_regions,
            "episodes": episode_details,
        }
        return merged, metrics


def extract_contiguous_regions(timestamps: np.ndarray, flags: np.ndarray) -> List[Tuple[int, int]]:
    """Collapse binary flag arrays into inclusive (start_timestamp, end_timestamp) intervals."""
    regions: List[Tuple[int, int]] = []
    in_region = False
    start_ts = 0

    for ts, flag in zip(timestamps, flags):
        if flag == 1 and not in_region:
            in_region = True
            start_ts = int(ts)
        elif flag == 0 and in_region:
            in_region = False
            regions.append((start_ts, int(ts) - 1))

    if in_region:
        regions.append((start_ts, int(timestamps[-1])))
    return regions
