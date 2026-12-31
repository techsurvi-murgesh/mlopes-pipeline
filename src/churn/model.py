"""The model definition.

WHY THIS FILE EXISTS
--------------------
We keep "what the model is" separate from "how it's trained". This module just
assembles the full prediction pipeline:

    raw row  ->  [preprocessing]  ->  [classifier]  ->  churn probability

Because preprocessing and the classifier live inside ONE scikit-learn Pipeline
object, we can save a single file and the API gets both for free. That single
object is sometimes called the "model artifact".

The classifier is a Gradient Boosting model (an ensemble of decision trees).
It's a strong, fully open-source default for tabular data and needs no GPU.
To swap in a different model, you only change this file — nothing else.
"""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.features import build_preprocessor


def build_model() -> Pipeline:
    """Return an untrained pipeline: preprocessing + classifier."""
    classifier = HistGradientBoostingClassifier(
        max_iter=settings.n_estimators,
        max_depth=settings.max_depth,
        learning_rate=settings.learning_rate,
        random_state=settings.random_state,
    )

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", classifier),
        ]
    )
