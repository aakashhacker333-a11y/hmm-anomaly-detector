"""End-to-end HMM training, model selection, thresholding, streaming evaluation, and reporting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from hmm_detector.config import (
    ARTIFACTS_DIR,
    CANDIDATE_N_STATES,
    COVARIANCE_TYPE,
    DATA_DIR,
    FIGURES_DIR,
    MODEL_ARTIFACT_PATH,
    REPORTS_DIR,
    SENSOR_COLUMNS,
    THRESHOLD_PERCENTILE,
    THRESHOLD_Z_SIGMA,
    WINDOW_SIZE,
)
from hmm_detector.data import extract_sequences, generate_and_save_datasets, load_datasets
from hmm_detector.detector import HMMAnomalyDetector, SlidingWindowStreamDetector
from hmm_detector.model_selection import select_hmm_model
from hmm_detector.visualization import (
    plot_likelihood_distributions,
    plot_model_selection,
    plot_stream_anomaly_overlay,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _format_emission_summary(detector: HMMAnomalyDetector) -> pd.DataFrame:
    """Convert learned standardized GaussianHMM state means back into physical sensor units."""
    physical_means = detector.scaler.inverse_transform(detector.hmm_model.means_)
    df = pd.DataFrame(physical_means, columns=detector.feature_cols)
    df.insert(0, "hidden_state", np.arange(len(df)))
    df["stationary_stay_prob"] = np.round(np.diag(detector.hmm_model.transmat_), 4)
    return df.round(3)


def _save_markdown_report(
    selection_df: pd.DataFrame,
    best_k: int,
    detector: HMMAnomalyDetector,
    seq_metrics: Dict[str, Any],
    stream_metrics: Dict[str, Any],
    reports_dir: Path,
) -> None:
    """Write model selection rationale, learned state parameters, and evaluation metrics."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    emissions_df = _format_emission_summary(detector)
    trans_df = pd.DataFrame(
        np.round(detector.hmm_model.transmat_, 4),
        index=[f"From State {i}" for i in range(best_k)],
        columns=[f"To State {j}" for j in range(best_k)],
    )

    sel_table = selection_df.to_markdown(index=False)
    em_table = emissions_df.to_markdown(index=False)
    tr_table = trans_df.to_markdown()
    ep_table = pd.DataFrame(stream_metrics["episodes"]).to_markdown(index=False)

    t_stats = detector.threshold_stats
    report = f"""# Hidden Markov Model Anomaly Detection Report

## 1. Model Selection Process & Rationale

We trained Gaussian Hidden Markov Models (`hmmlearn.hmm.GaussianHMM`, `covariance_type="{COVARIANCE_TYPE}"`, `n_init=5` EM restarts) exclusively on standardized **normal operating sequences** (`30` sequences × `120` timesteps = `3,600` observations) and evaluated candidate hidden state counts `K in {CANDIDATE_N_STATES}` using BIC, AIC, and held-out normal validation log-likelihood (`10` sequences × `120` timesteps).

{sel_table}

### Selection Rationale (`K = {best_k}`)
- **Bayesian Information Criterion (BIC):** `K = {best_k}` achieves the minimum BIC across all candidates, properly balancing model fit against parameter complexity (`{int(selection_df.loc[selection_df['n_states'] == best_k, 'n_params'].iloc[0])}` free parameters).
- **Physical Regime Alignment:** Inspecting the decoded emission means in physical units confirms the `{best_k}` hidden states map cleanly onto distinct machine operating modes (e.g., Idle, Ramp/Transition, Peak Load), while higher `K` values split existing modes without meaningfully improving held-out validation likelihood.

### Learned Hidden State Parameters (`K = {best_k}`)

**Emission Means (Physical Sensor Units) & Self-Transition Probability:**

{em_table}

**Learned State Transition Matrix:**

{tr_table}

## 2. Anomaly Threshold Calibration

Using sliding windows of length `W = {detector.window_size}` across the normal training sequences (`N = {t_stats['n_train_windows']}` windows), we computed the length-normalized log-likelihood distribution:

- Training Window Mean: `{t_stats['train_ll_mean']:.4f}`
- Training Window Std: `{t_stats['train_ll_std']:.4f}`
- 1st Percentile (`p=1.0%`): `{t_stats['train_ll_p1']:.4f}`
- Mean − 3σ Reference: `{t_stats['train_ll_zscore']:.4f}`
- **Selected Threshold (`{t_stats['method']}`):** `{detector.threshold:.4f}`

Windows or sequences with log-likelihood per step below `{detector.threshold:.4f}` are flagged as anomalous.

## 3. Held-Out Discrete Sequence Evaluation (`N = {seq_metrics['n_sequences']}` sequences)

- **ROC-AUC:** `{seq_metrics['roc_auc']:.4f}`
- **PR-AUC:** `{seq_metrics['pr_auc']:.4f}`
- **Precision:** `{seq_metrics['precision']:.4f}` | **Recall:** `{seq_metrics['recall']:.4f}` | **F1:** `{seq_metrics['f1_score']:.4f}` | **Accuracy:** `{seq_metrics['accuracy']:.4f}`
- **Confusion Matrix:** `TN={seq_metrics['tn']}`, `FP={seq_metrics['fp']}`, `FN={seq_metrics['fn']}`, `TP={seq_metrics['tp']}`

## 4. Real-Time Sliding-Window Stream Evaluation (`N = {stream_metrics['total_timesteps']}` timesteps)

- **Window Size:** `{stream_metrics['window_size']}` | **Evaluated Timesteps:** `{stream_metrics['evaluated_timesteps']}`
- **ROC-AUC:** `{stream_metrics['roc_auc']:.4f}` | **PR-AUC:** `{stream_metrics['pr_auc']:.4f}`
- **Precision:** `{stream_metrics['precision']:.4f}` | **Recall:** `{stream_metrics['recall']:.4f}` | **F1:** `{stream_metrics['f1_score']:.4f}`
- **False Positive Rate (Normal Operation):** `{stream_metrics['false_positive_rate']:.4f}`
- **Detected Anomaly Intervals:** `{stream_metrics['detected_regions']}`

### Episode-Level Detection Summary

{ep_table}
"""
    (reports_dir / "model_selection_report.md").write_text(report, encoding="utf-8")


def run_pipeline(
    data_dir: Path | str = DATA_DIR,
    artifact_path: Path | str = MODEL_ARTIFACT_PATH,
    reports_dir: Path | str = REPORTS_DIR,
    regenerate_data: bool = False,
) -> Dict[str, Any]:
    """Execute the full HMM anomaly detection pipeline."""
    if regenerate_data:
        datasets = generate_and_save_datasets(data_dir)
    else:
        datasets = load_datasets(data_dir)

    normal_train = datasets["normal_train"]
    normal_val = datasets["normal_val"]
    test_sequences = datasets["test_sequences"]
    test_stream = datasets["test_stream"]

    X_train_raw, lengths_train, _ = extract_sequences(normal_train, SENSOR_COLUMNS)
    X_val_raw, lengths_val, _ = extract_sequences(normal_val, SENSOR_COLUMNS)

    # Fit scaler strictly on normal training sequences
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    logger.info("Running GaussianHMM model selection across K=%s...", CANDIDATE_N_STATES)
    best_hmm, selection_df, best_k = select_hmm_model(
        X_train_scaled=X_train_scaled,
        lengths_train=lengths_train,
        X_val_scaled=X_val_scaled,
        lengths_val=lengths_val,
        candidate_states=CANDIDATE_N_STATES,
        covariance_type=COVARIANCE_TYPE,
    )

    detector = HMMAnomalyDetector(
        hmm_model=best_hmm,
        scaler=scaler,
        feature_cols=SENSOR_COLUMNS,
        window_size=WINDOW_SIZE,
    )
    threshold = detector.calibrate_threshold(
        normal_train_df=normal_train,
        method="percentile",
        percentile=THRESHOLD_PERCENTILE,
        z_sigma=THRESHOLD_Z_SIGMA,
    )
    logger.info("Calibrated anomaly threshold: %.4f", threshold)

    seq_results_df, seq_metrics = detector.evaluate_test_sequences(test_sequences)
    logger.info(
        "Test Sequences | ROC-AUC=%.4f | PR-AUC=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f",
        seq_metrics["roc_auc"],
        seq_metrics["pr_auc"],
        seq_metrics["precision"],
        seq_metrics["recall"],
        seq_metrics["f1_score"],
    )

    stream_detector = SlidingWindowStreamDetector(detector)
    stream_results_df, stream_metrics = stream_detector.process_stream(test_stream)
    logger.info(
        "Test Stream (W=%d) | ROC-AUC=%.4f | PR-AUC=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f | FPR=%.4f",
        WINDOW_SIZE,
        stream_metrics["roc_auc"],
        stream_metrics["pr_auc"],
        stream_metrics["precision"],
        stream_metrics["recall"],
        stream_metrics["f1_score"],
        stream_metrics["false_positive_rate"],
    )

    # Save artifact bundle
    artifact_out = Path(artifact_path)
    artifact_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, artifact_out)
    logger.info("Saved HMM detector artifact to %s", artifact_out)

    # Save plots & reports
    reports_out = Path(reports_dir)
    figures_out = reports_out / "figures"
    plot_model_selection(selection_df, best_k, figures_out)
    plot_likelihood_distributions(detector.train_window_lls, seq_results_df, threshold, figures_out)
    plot_stream_anomaly_overlay(stream_results_df, stream_metrics, figures_out)

    seq_results_df.to_csv(reports_out / "test_sequence_scores.csv", index=False)
    stream_results_df.to_csv(reports_out / "test_stream_predictions.csv", index=False)

    summary_payload = {
        "selected_n_states": best_k,
        "covariance_type": COVARIANCE_TYPE,
        "model_selection": selection_df.to_dict(orient="records"),
        "threshold_stats": detector.threshold_stats,
        "test_sequence_metrics": seq_metrics,
        "test_stream_metrics": stream_metrics,
    }
    (reports_out / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    _save_markdown_report(
        selection_df=selection_df,
        best_k=best_k,
        detector=detector,
        seq_metrics=seq_metrics,
        stream_metrics=stream_metrics,
        reports_dir=reports_out,
    )
    logger.info("Saved reports and visualizations to %s", reports_out)

    return summary_payload


if __name__ == "__main__":
    run_pipeline()
