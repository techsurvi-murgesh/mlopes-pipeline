"""Model evaluation.

WHY THIS FILE EXISTS
--------------------
"Is the model any good?" must be answered with numbers, on data the model has
never seen (the test set). We centralise the metrics here so training, tests,
and monitoring all measure quality the same way.

The metrics we compute:
  - accuracy     : fraction of correct predictions. Easy to read, but
                   misleading when classes are imbalanced.
  - precision    : of the customers we flagged as churners, how many really
                   churned? (high precision = few false alarms)
  - recall       : of the customers who actually churned, how many did we
                   catch? (high recall = few missed churners)
  - f1           : the balance between precision and recall.
  - roc_auc      : how well the model RANKS churners above non-churners,
                   across all thresholds. 0.5 = random, 1.0 = perfect. This is
                   usually the headline metric for a churn model.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute a dictionary of evaluation metrics on the test set."""
    predictions = model.predict(X_test)
    # predict_proba gives [P(stay), P(churn)]; we want the churn probability.
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
