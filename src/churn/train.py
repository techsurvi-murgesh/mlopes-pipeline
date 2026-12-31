"""Training entry point.

WHY THIS FILE EXISTS
--------------------
This is the script that turns data into a saved, versioned model. Run it with:

    python -m churn.train      (or: make train)

It ties the whole pipeline together and does the three things every
production training job must do:

  1. TRAIN      the model on the training split.
  2. EVALUATE   it on the held-out test split (honest quality numbers).
  3. TRACK      everything in MLflow — the parameters used, the metrics
                achieved, and the model artifact itself — so every run is
                recorded and comparable. This is "experiment tracking", and it
                is what separates MLOps from running code in a notebook: you
                can always answer "which settings produced this model, and how
                good was it?" months later.

Finally it saves the model to ./models so the API can serve it.
"""

from __future__ import annotations

import json
import logging

import joblib
import mlflow
from mlflow.models import infer_signature

from churn.config import settings
from churn.data import load_dataset, split_dataset
from churn.evaluate import evaluate
from churn.model import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn.train")


def main() -> dict[str, float]:
    # --- 0. Make sure output folders exist -------------------------------
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Point MLflow at our tracking location ------------------------
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    # --- 2. Data ---------------------------------------------------------
    log.info("Loading dataset...")
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    log.info("Train rows: %d | Test rows: %d", len(X_train), len(X_test))

    # Everything inside this `with` block is recorded as one MLflow "run".
    with mlflow.start_run() as run:
        # --- 3. Log the hyperparameters we're using ---------------------
        params = {
            "n_estimators": settings.n_estimators,
            "max_depth": settings.max_depth,
            "learning_rate": settings.learning_rate,
            "random_state": settings.random_state,
            "n_samples": len(df),
        }
        mlflow.log_params(params)

        # --- 4. Train ----------------------------------------------------
        log.info("Training model...")
        model = build_model()
        model.fit(X_train, y_train)

        # --- 5. Evaluate + log metrics ----------------------------------
        metrics = evaluate(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        log.info("Metrics: %s", json.dumps(metrics, indent=2))

        # --- 6. Log the model artifact to MLflow ------------------------
        # The "signature" records the expected input/output schema, so MLflow
        # can validate inputs later and others know how to call the model.
        signature = infer_signature(X_test, model.predict(X_test))
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=X_test.iloc[:2],
        )

        # --- 7. Save a plain copy for the API to load -------------------
        joblib.dump(model, settings.model_path)
        settings.metrics_path.write_text(json.dumps(metrics, indent=2))

        log.info("Saved model to %s", settings.model_path)
        log.info("MLflow run id: %s", run.info.run_id)

    return metrics


if __name__ == "__main__":
    main()
