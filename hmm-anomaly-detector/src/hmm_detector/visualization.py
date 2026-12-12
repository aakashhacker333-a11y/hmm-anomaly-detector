"""Visualizations for HMM model selection, likelihood distributions, and anomaly overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_model_selection(
    selection_df: pd.DataFrame,
    best_k: int,
    figures_dir: Path,
) -> Path:
    """Plot AIC, BIC, and held-out validation log-likelihood across hidden state counts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        selection_df["n_states"],
        selection_df["bic"],
        marker="o",
        linewidth=2,
        color="#1d3557",
        label="BIC",
    )
    axes[0].plot(
        selection_df["n_states"],
        selection_df["aic"],
        marker="s",
        linewidth=2,
        linestyle="--",
        color="#457b9d",
        label="AIC",
    )
    axes[0].axvline(best_k, color="#e63946", linestyle=":", linewidth=2, label=f"Selected K = {best_k}")
    axes[0].set_title("Information Criteria vs. Hidden States (Lower is Better)")
    axes[0].set_xlabel("Number of Hidden States (K)")
    axes[0].set_ylabel("Information Criterion")
    axes[0].set_xticks(selection_df["n_states"])
    axes[0].legend()

    axes[1].plot(
        selection_df["n_states"],
        selection_df["train_ll_per_step"],
        marker="o",
        linewidth=2,
        color="#2a9d8f",
        label="Train Log-Likelihood / step",
    )
    axes[1].plot(
        selection_df["n_states"],
        selection_df["val_ll_per_step"],
        marker="^",
        linewidth=2,
        color="#e76f51",
        label="Validation Log-Likelihood / step",
    )
    axes[1].axvline(best_k, color="#e63946", linestyle=":", linewidth=2, label=f"Selected K = {best_k}")
    axes[1].set_title("Log-Likelihood per Timestep vs. Hidden States")
    axes[1].set_xlabel("Number of Hidden States (K)")
    axes[1].set_ylabel("Mean Log-Likelihood per Step")
    axes[1].set_xticks(selection_df["n_states"])
    axes[1].legend()

    out_path = figures_dir / "model_selection.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_likelihood_distributions(
    train_window_lls: np.ndarray,
    seq_results_df: pd.DataFrame,
    threshold: float,
    figures_dir: Path,
) -> Path:
    """Plot normal vs. anomalous sequence log-likelihood distributions and anomaly threshold."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(11, 5.5))

    normal_test_lls = seq_results_df.loc[
        seq_results_df["y_true"] == 0, "log_likelihood_per_step"
    ].to_numpy()
    anom_test_lls = seq_results_df.loc[
        seq_results_df["y_true"] == 1, "log_likelihood_per_step"
    ].to_numpy()

    sns.kdeplot(
        train_window_lls,
        ax=ax,
        fill=True,
        alpha=0.25,
        color="#2a9d8f",
        linewidth=2,
        label=f"Normal Train Windows (N={len(train_window_lls)})",
    )
    ax.hist(
        normal_test_lls,
        bins=12,
        density=True,
        alpha=0.55,
        color="#264653",
        label=f"Normal Test Sequences (N={len(normal_test_lls)})",
    )
    ax.hist(
        anom_test_lls,
        bins=12,
        density=True,
        alpha=0.60,
        color="#e63946",
        label=f"Anomalous Test Sequences (N={len(anom_test_lls)})",
    )
    ax.axvline(
        threshold,
        color="#b5179e",
        linestyle="--",
        linewidth=2.2,
        label=f"Anomaly Threshold = {threshold:.3f}",
    )

    ax.set_title("Log-Likelihood per Timestep: Normal vs. Anomalous Sequences")
    ax.set_xlabel("Length-Normalized Log-Likelihood")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left")

    out_path = figures_dir / "likelihood_distributions.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_stream_anomaly_overlay(
    stream_results_df: pd.DataFrame,
    stream_metrics: Dict[str, Any],
    figures_dir: Path,
) -> Path:
    """Overlay raw sensor readings with detected anomaly regions and sliding-window likelihoods."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    ts = stream_results_df["timestamp"].to_numpy()
    detected_regions = stream_metrics["detected_regions"]
    episodes = stream_metrics["episodes"]
    threshold = stream_metrics["threshold"]

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    sensor_specs = [
        ("vibration", "Vibration (mm/s)", "#1d3557"),
        ("temperature", "Temperature (°C)", "#e76f51"),
        ("acoustic", "Acoustic (dB)", "#2a9d8f"),
    ]

    for ax, (col, ylabel, color) in zip(axes[:3], sensor_specs):
        ax.plot(ts, stream_results_df[col], color=color, linewidth=1.1, label=col.capitalize())

        for idx, (start, end) in enumerate(detected_regions):
            ax.axvspan(
                start,
                end,
                color="#e63946",
                alpha=0.22,
                label="Detected Anomaly Region" if idx == 0 else None,
            )

        for ep in episodes:
            ax.axvline(ep["true_start"], color="#6c757d", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.axvline(ep["true_end"], color="#6c757d", linestyle="--", linewidth=1.0, alpha=0.8)

        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=9)

    # Annotate true anomaly episodes on top axis
    y_top = axes[0].get_ylim()[1]
    for ep in episodes:
        mid = 0.5 * (ep["true_start"] + ep["true_end"])
        label = ep["anomaly_type"].replace("_", " ").title()
        axes[0].text(
            mid,
            y_top * 0.93,
            label,
            ha="center",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff3cd", edgecolor="#adb5bd", alpha=0.9),
        )
    axes[0].set_title(
        f"Real-Time HMM Sliding-Window Anomaly Detection (W={stream_metrics['window_size']}, "
        f"Precision={stream_metrics['precision']:.3f}, Recall={stream_metrics['recall']:.3f}, F1={stream_metrics['f1_score']:.3f})"
    )

    # Bottom panel: sliding-window log-likelihood trajectory
    ready_mask = stream_results_df["window_ready"].astype(bool)
    axes[3].plot(
        stream_results_df.loc[ready_mask, "timestamp"],
        stream_results_df.loc[ready_mask, "log_likelihood_per_step"],
        color="#264653",
        linewidth=1.3,
        label="Sliding-Window Log-Likelihood / step",
    )
    axes[3].axhline(
        threshold,
        color="#e63946",
        linestyle="--",
        linewidth=1.8,
        label=f"Threshold ({threshold:.3f})",
    )
    for start, end in detected_regions:
        axes[3].axvspan(start, end, color="#e63946", alpha=0.18)

    axes[3].set_ylabel("Log-Likelihood / step")
    axes[3].set_xlabel("Stream Timestep")
    axes[3].legend(loc="lower right", fontsize=9)

    out_path = figures_dir / "anomaly_detection_overlay.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
