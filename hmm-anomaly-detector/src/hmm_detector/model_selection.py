"""HMM model selection across candidate hidden state counts using BIC, AIC, and validation likelihood."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from hmm_detector.config import (
    CANDIDATE_N_STATES,
    COVARIANCE_TYPE,
    HMM_N_INIT,
    HMM_N_ITER,
    HMM_TOL,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


@dataclass
class CandidateHMMResult:
    """Evaluation summary for a candidate GaussianHMM configuration."""

    n_states: int
    n_params: int
    train_log_likelihood: float
    train_ll_per_step: float
    val_log_likelihood: float
    val_ll_per_step: float
    aic: float
    bic: float
    converged: bool


def count_hmm_parameters(
    n_states: int,
    n_features: int,
    covariance_type: str = COVARIANCE_TYPE,
) -> int:
    """Compute exact number of free parameters in a GaussianHMM."""
    start_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features

    if covariance_type == "full":
        cov_params = n_states * (n_features * (n_features + 1) // 2)
    elif covariance_type == "diag":
        cov_params = n_states * n_features
    elif covariance_type == "spherical":
        cov_params = n_states
    elif covariance_type == "tied":
        cov_params = n_features * (n_features + 1) // 2
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    return int(start_params + trans_params + mean_params + cov_params)


def fit_best_gaussian_hmm(
    X_train: np.ndarray,
    lengths_train: List[int],
    n_states: int,
    covariance_type: str = COVARIANCE_TYPE,
    n_iter: int = HMM_N_ITER,
    tol: float = HMM_TOL,
    n_init: int = HMM_N_INIT,
    seed: int = RANDOM_STATE,
) -> GaussianHMM:
    """Fit GaussianHMM with multiple EM initializations and return the highest-likelihood fit."""
    best_model: GaussianHMM | None = None
    best_score = float("-inf")

    for init_idx in range(n_init):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            random_state=seed + init_idx * 17 + n_states,
        )
        model.fit(X_train, lengths_train)
        score = float(model.score(X_train, lengths_train))
        if score > best_score:
            best_score = score
            best_model = model

    assert best_model is not None
    return best_model


def select_hmm_model(
    X_train_scaled: np.ndarray,
    lengths_train: List[int],
    X_val_scaled: np.ndarray,
    lengths_val: List[int],
    candidate_states: List[int] = CANDIDATE_N_STATES,
    covariance_type: str = COVARIANCE_TYPE,
) -> Tuple[GaussianHMM, pd.DataFrame, int]:
    """Evaluate candidate state counts and select the best GaussianHMM by lowest BIC."""
    n_train_samples, n_features = X_train_scaled.shape
    n_val_samples = X_val_scaled.shape[0]

    records: List[CandidateHMMResult] = []
    fitted_models: dict[int, GaussianHMM] = {}

    for k in candidate_states:
        model = fit_best_gaussian_hmm(
            X_train=X_train_scaled,
            lengths_train=lengths_train,
            n_states=k,
            covariance_type=covariance_type,
        )
        train_ll = float(model.score(X_train_scaled, lengths_train))
        val_ll = float(model.score(X_val_scaled, lengths_val))
        n_params = count_hmm_parameters(k, n_features, covariance_type=covariance_type)
        aic = 2.0 * n_params - 2.0 * train_ll
        bic = n_params * np.log(n_train_samples) - 2.0 * train_ll

        records.append(
            CandidateHMMResult(
                n_states=k,
                n_params=n_params,
                train_log_likelihood=round(train_ll, 2),
                train_ll_per_step=round(train_ll / n_train_samples, 5),
                val_log_likelihood=round(val_ll, 2),
                val_ll_per_step=round(val_ll / n_val_samples, 5),
                aic=round(aic, 2),
                bic=round(bic, 2),
                converged=bool(model.monitor_.converged),
            )
        )
        fitted_models[k] = model
        logger.info(
            "K=%d | params=%d | train_ll/step=%.4f | val_ll/step=%.4f | AIC=%.1f | BIC=%.1f",
            k,
            n_params,
            train_ll / n_train_samples,
            val_ll / n_val_samples,
            aic,
            bic,
        )

    selection_df = pd.DataFrame([r.__dict__ for r in records])
    best_row = selection_df.loc[selection_df["bic"].idxmin()]
    best_k = int(best_row["n_states"])
    logger.info("Selected K=%d states via minimum BIC (BIC=%.1f)", best_k, best_row["bic"])

    return fitted_models[best_k], selection_df, best_k
