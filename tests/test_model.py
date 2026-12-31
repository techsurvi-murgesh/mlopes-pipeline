"""Tests for the model pipeline and its quality.

These assert two things:
  1. The pipeline can train and predict without error (a "smoke test").
  2. The trained model is actually better than guessing (a quality gate).

A quality gate is a key MLOps idea: CI should refuse to ship a model that is
no better than chance, catching a broken training run automatically.
"""

from churn.data import generate_dataset, split_dataset
from churn.evaluate import evaluate
from churn.model import build_model


def test_model_trains_and_predicts():
    df = generate_dataset(n_samples=1500, random_state=0)
    X_train, X_test, y_train, y_test = split_dataset(df)

    model = build_model()
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    # Probabilities for the two classes must sum to 1.
    assert abs(probs[0].sum() - 1.0) < 1e-6


def test_model_beats_random():
    df = generate_dataset(n_samples=3000, random_state=0)
    X_train, X_test, y_train, y_test = split_dataset(df)

    model = build_model()
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    # ROC-AUC of 0.5 is random guessing. Our signal should push well past it.
    assert metrics["roc_auc"] > 0.7
