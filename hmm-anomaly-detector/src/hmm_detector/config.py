"""Configuration constants for the HMM sensor anomaly detection pipeline."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "hmm_anomaly_detector.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

SENSOR_COLUMNS = ["vibration", "temperature", "acoustic"]

# HMM Model Selection Grid
CANDIDATE_N_STATES = [2, 3, 4, 5, 6]
COVARIANCE_TYPE = "full"
HMM_N_ITER = 200
HMM_TOL = 1e-4
HMM_N_INIT = 5

# Sliding Window & Thresholding
WINDOW_SIZE = 25
WINDOW_STEP = 1
THRESHOLD_PERCENTILE = 1.0  # 1st percentile of normal training window log-likelihoods
THRESHOLD_Z_SIGMA = 3.0     # Alternative: mean - 3.0 * std
