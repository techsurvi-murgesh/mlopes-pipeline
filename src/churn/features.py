"""Feature preprocessing.

WHY THIS FILE EXISTS
--------------------
Models only understand numbers. Raw data has text categories ("month_to_month")
and numeric columns on wildly different scales (age ~ 18-85, total_charges ~
0-14000). Preprocessing turns raw rows into a clean numeric matrix.

THE #1 MLOps RULE THIS FILE ENFORCES: *the exact same preprocessing must run at
training time and at prediction time.* If training scales a column one way and
the API scales it another way, your model silently makes garbage predictions.
This is called training/serving skew and it is one of the most common ways ML
systems break in production.

We prevent it by expressing preprocessing as a scikit-learn ``Pipeline``. The
pipeline is saved together with the model, so serving replays the identical
steps automatically — impossible to drift apart.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing transformer.

    Numeric columns:   fill any missing values with the median, then
                       standardise (mean 0, std 1) so no single column
                       dominates just because of its scale.

    Categorical columns: fill missing values with the most frequent category,
                       then one-hot encode (turn each category into its own
                       0/1 column). ``handle_unknown="ignore"`` means a brand
                       new category seen only in production won't crash the API.
    """
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
