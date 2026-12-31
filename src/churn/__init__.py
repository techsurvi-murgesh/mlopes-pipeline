"""churn — a small, production-shaped MLOps project.

This package contains everything needed to go from raw data to a
monitored, served machine-learning model:

    data      -> load / generate / split the dataset
    features  -> the preprocessing pipeline (turns raw rows into numbers)
    model     -> defines the model and bundles it with preprocessing
    train     -> trains the model and records the experiment in MLflow
    evaluate  -> scores a trained model on held-out data
    api/      -> a FastAPI web service that serves predictions

Read docs/03-walkthrough.md for a guided tour.
"""

__version__ = "0.1.0"
