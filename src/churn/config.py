"""Central configuration.

WHY THIS FILE EXISTS
--------------------
In a toy notebook you scatter constants ("test_size=0.2", file paths, random
seeds) all over the code. In production that becomes a nightmare: you can never
tell what settings produced a given model, and you can't change behaviour
between environments (your laptop vs. a server) without editing code.

The fix is to put every "knob" in ONE place and let it be overridden by
environment variables. That is exactly what pydantic-settings gives us:

    - defaults live here, in code (good for reproducibility)
    - any value can be overridden with an env var, e.g. CHURN_RANDOM_STATE=7
      (good for running the same code in different places)
    - values are validated (a typo like RANDOM_STATE="abc" fails loudly)
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# The project root = two levels up from this file (src/churn/config.py -> repo).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All tunable settings for the project.

    Every field can be overridden by an environment variable with the
    prefix ``CHURN_`` (e.g. the field ``random_state`` <- ``CHURN_RANDOM_STATE``).
    """

    model_config = SettingsConfigDict(
        env_prefix="CHURN_",
        env_file=".env",
        extra="ignore",
    )

    # --- Reproducibility -------------------------------------------------
    # A fixed random seed means "random" splits and model initialisation are
    # identical every run. Reproducibility is a core MLOps principle: the same
    # code + data + seed must always give the same model.
    random_state: int = 42

    # --- Data ------------------------------------------------------------
    n_samples: int = 5000  # rows in the generated demo dataset
    test_size: float = 0.2  # fraction held out for the test set
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_path: Path = PROJECT_ROOT / "data" / "churn.csv"

    # --- Model artifacts -------------------------------------------------
    # The trained model is saved here so the API can load it without retraining.
    models_dir: Path = PROJECT_ROOT / "models"
    model_path: Path = PROJECT_ROOT / "models" / "model.joblib"
    metrics_path: Path = PROJECT_ROOT / "models" / "metrics.json"

    # --- Experiment tracking (MLflow) ------------------------------------
    # By default MLflow logs to a local ./mlruns folder, so nothing extra has
    # to be running. Point this at a server (http://...) to use a shared one.
    mlflow_tracking_uri: str = f"file://{PROJECT_ROOT / 'mlruns'}"
    mlflow_experiment_name: str = "churn-prediction"

    # --- Model hyperparameters -------------------------------------------
    # Exposed here so experiments are reproducible and easy to sweep.
    n_estimators: int = 300
    max_depth: int = 8
    learning_rate: float = 0.05


# A single shared instance the rest of the code imports.
settings = Settings()
