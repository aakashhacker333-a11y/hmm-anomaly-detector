# Hidden Markov Model Anomaly Detection Report

## 1. Model Selection Process & Rationale

We trained Gaussian Hidden Markov Models (`hmmlearn.hmm.GaussianHMM`, `covariance_type="full"`, `n_init=5` EM restarts) exclusively on standardized **normal operating sequences** (`30` sequences × `120` timesteps = `3,600` observations) and evaluated candidate hidden state counts `K in [2, 3, 4, 5, 6]` using BIC, AIC, and held-out normal validation log-likelihood (`10` sequences × `120` timesteps).

|   n_states |   n_params |   train_log_likelihood |   train_ll_per_step |   val_log_likelihood |   val_ll_per_step |      aic |      bic | converged   |
|-----------:|-----------:|-----------------------:|--------------------:|---------------------:|------------------:|---------:|---------:|:------------|
|          2 |         21 |                 310.98 |             0.08638 |               119.2  |           0.09933 |  -579.96 |  -450    | True        |
|          3 |         35 |                3781.58 |             1.05044 |              1264.57 |           1.05381 | -7493.16 | -7276.56 | True        |
|          4 |         51 |                3797.05 |             1.05474 |              1259.82 |           1.04985 | -7492.11 | -7176.48 | True        |
|          5 |         69 |                3804.64 |             1.05685 |              1260.57 |           1.05047 | -7471.29 | -7044.27 | True        |
|          6 |         89 |                3823.03 |             1.06195 |              1246.62 |           1.03885 | -7468.06 | -6917.27 | True        |

### Selection Rationale (`K = 3`)
- **Bayesian Information Criterion (BIC):** `K = 3` achieves the minimum BIC across all candidates, properly balancing model fit against parameter complexity (`35` free parameters).
- **Physical Regime Alignment:** Inspecting the decoded emission means in physical units confirms the `3` hidden states map cleanly onto distinct machine operating modes (e.g., Idle, Ramp/Transition, Peak Load), while higher `K` values split existing modes without meaningfully improving held-out validation likelihood.

### Learned Hidden State Parameters (`K = 3`)

**Emission Means (Physical Sensor Units) & Self-Transition Probability:**

|   hidden_state |   vibration |   temperature |   acoustic |   stationary_stay_prob |
|---------------:|------------:|--------------:|-----------:|-----------------------:|
|              0 |       0.754 |        55     |     51.971 |                  0.79  |
|              1 |       1.248 |        68.027 |     69.96  |                  0.899 |
|              2 |       0.247 |        41.929 |     31.991 |                  0.846 |

**Learned State Transition Matrix:**

|              |   To State 0 |   To State 1 |   To State 2 |
|:-------------|-------------:|-------------:|-------------:|
| From State 0 |       0.7903 |       0.1643 |       0.0455 |
| From State 1 |       0.0382 |       0.8986 |       0.0632 |
| From State 2 |       0.1414 |       0.0129 |       0.8456 |

## 2. Anomaly Threshold Calibration

Using sliding windows of length `W = 25` across the normal training sequences (`N = 2880` windows), we computed the length-normalized log-likelihood distribution:

- Training Window Mean: `1.0072`
- Training Window Std: `0.2971`
- 1st Percentile (`p=1.0%`): `0.3519`
- Mean − 3σ Reference: `0.1161`
- **Selected Threshold (`percentile`):** `0.3519`

Windows or sequences with log-likelihood per step below `0.3519` are flagged as anomalous.

## 3. Held-Out Discrete Sequence Evaluation (`N = 35` sequences)

- **ROC-AUC:** `1.0000`
- **PR-AUC:** `1.0000`
- **Precision:** `1.0000` | **Recall:** `1.0000` | **F1:** `1.0000` | **Accuracy:** `1.0000`
- **Confusion Matrix:** `TN=20`, `FP=0`, `FN=0`, `TP=15`

## 4. Real-Time Sliding-Window Stream Evaluation (`N = 1200` timesteps)

- **Window Size:** `25` | **Evaluated Timesteps:** `1176`
- **ROC-AUC:** `0.9713` | **PR-AUC:** `0.8672`
- **Precision:** `0.7453` | **Recall:** `1.0000` | **F1:** `0.8541`
- **False Positive Rate (Normal Operation):** `0.0876`
- **Detected Anomaly Intervals:** `[(240, 333), (346, 346), (540, 542), (580, 693), (752, 757), (920, 1023)]`

### Episode-Level Detection Summary

| anomaly_type        |   true_start |   true_end | detected   |   detection_latency_steps |   coverage_rate |
|:--------------------|-------------:|-----------:|:-----------|--------------------------:|----------------:|
| bearing_spike       |          240 |        309 | True       |                         0 |               1 |
| thermal_drift       |          580 |        669 | True       |                         0 |               1 |
| erratic_oscillation |          920 |        999 | True       |                         0 |               1 |
