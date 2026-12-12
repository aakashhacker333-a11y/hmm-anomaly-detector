# Real-Time Sensor Anomaly Detector with Hidden Markov Models

A real-time sequential anomaly detection system built with **Gaussian Hidden Markov Models (`hmmlearn`)** to identify abnormal machine behavior across multi-channel sensor streams (`vibration`, `temperature`, `acoustic`).

## Project Structure

```text
hmm-anomaly-detector/
├── artifacts/
│   └── hmm_anomaly_detector.joblib        # Trained StandardScaler + GaussianHMM + threshold
├── data/
│   ├── normal_train.csv                   # 30 normal sequences x 120 timesteps (3,600 rows)
│   ├── normal_val.csv                     # 10 normal sequences x 120 timesteps (1,200 rows)
│   ├── test_sequences.csv                 # 35 discrete sequences (20 normal, 15 anomalous)
│   └── test_stream.csv                    # 1,200-step continuous stream with 3 anomaly episodes
├── reports/
│   ├── model_selection_report.md          # Model selection rationale, state summary, & metrics
│   ├── metrics_summary.json               # Machine-readable evaluation & threshold stats
│   ├── test_sequence_scores.csv           # Per-sequence log-likelihood scores & predictions
│   ├── test_stream_predictions.csv        # Timestep-level sliding window outputs
│   └── figures/
│       ├── model_selection.png            # AIC, BIC, & validation likelihood across K=2..6
│       ├── likelihood_distributions.png   # Normal vs. anomalous log-likelihood distributions
│       └── anomaly_detection_overlay.png  # Raw sensor stream overlaid with anomaly regions
├── src/
│   └── hmm_detector/
│       ├── config.py                      # Feature schema, candidate K grid, window settings
│       ├── data.py                        # Multi-regime sensor simulation & sequence extraction
│       ├── model_selection.py             # Multi-init EM training & BIC/AIC model selection
│       ├── detector.py                    # Threshold calibration & SlidingWindowStreamDetector
│       ├── visualization.py               # Model selection, likelihood, & stream overlay plots
│       └── run_pipeline.py                # End-to-end training, evaluation, and reporting CLI
├── tests/
│   └── test_hmm_detector.py               # Automated pytest unit & integration tests
├── pyproject.toml
└── requirements.txt
```

## Methodology

1. **Normal Operating Regimes & Temporal Modeling**:
   - The simulated industrial machine cycles through 3 normal operating regimes (`Idle`, `Ramp`, `PeakLoad`).
   - Features are standardized using `StandardScaler` fit strictly on `normal_train.csv`.
   - `GaussianHMM` (`covariance_type="full"`, `n_init=5` EM restarts) learns both emission covariances and temporal state-transition probabilities.

2. **Model Selection (`src/hmm_detector/model_selection.py`)**:
   - Candidate hidden state counts `K in [2, 3, 4, 5, 6]` are evaluated using BIC, AIC, and held-out validation log-likelihood per timestep.
   - `K = 3` minimizes BIC (`-7276.56`) and AIC (`-7493.16`) while maximizing held-out normal validation log-likelihood (`1.05381` per step).

3. **Likelihood Thresholding & Real-Time Sliding Window (`src/hmm_detector/detector.py`)**:
   - Length-normalized log-likelihoods are computed across `2,880` sliding windows (`W = 25`) from `normal_train.csv`.
   - The anomaly threshold is set at the 1st percentile (`0.3519`) of normal training window likelihoods.
   - [`SlidingWindowStreamDetector`](src/hmm_detector/detector.py) ingests one observation at a time into a `deque(maxlen=25)` buffer and flags windows whose log-likelihood per step falls below `0.3519`.

## Observed Performance

- **Discrete Test Sequences (`N = 35`)**: `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`, `Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`.
- **Real-Time Continuous Stream (`N = 1,200`, `W = 25`)**: `ROC-AUC = 0.9713`, `PR-AUC = 0.8672`, `Precision = 0.7453`, `Recall = 1.0000`, `F1 = 0.8541`.
- **Episode Detection (`bearing_spike`, `thermal_drift`, `erratic_oscillation`)**: All 3 anomaly episodes detected with `0`-step onset latency and `100%` episode coverage.

## Quickstart

### 1. Run the Full Pipeline & Generate Reports

```powershell
cd C:\Users\khadk\.gemini\antigravity\scratch\hmm-anomaly-detector
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m hmm_detector.run_pipeline
```

### 2. Run Automated Tests

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -v tests
```
