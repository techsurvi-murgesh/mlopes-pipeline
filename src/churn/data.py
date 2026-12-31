"""Data loading and the dataset's schema.

WHY THIS FILE EXISTS
--------------------
"Where does the data come from, and what shape is it?" is the first question in
any ML project. We keep the answer in one module so every other part of the
code (training, the API, the tests) agrees on the exact columns and types.

For a learning project we *generate* a realistic synthetic churn dataset so
you need zero downloads and results are 100% reproducible. In a real project
this module is where you'd instead read from a database, a data warehouse, or
versioned files (e.g. with DVC). The rest of the pipeline wouldn't change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import settings

# ---------------------------------------------------------------------------
# The schema: the single source of truth for what a "row" looks like.
# Every other module imports these names instead of hard-coding strings.
# ---------------------------------------------------------------------------
TARGET = "churned"

NUMERIC_FEATURES = [
    "tenure_months",      # how long the customer has been with us
    "monthly_charges",    # their monthly bill
    "total_charges",      # lifetime spend so far
    "num_support_tickets",  # how many times they contacted support
    "age",
]

CATEGORICAL_FEATURES = [
    "contract_type",   # month-to-month / one_year / two_year
    "payment_method",  # card / bank_transfer / electronic_check / mailed_check
    "has_internet",    # yes / no
    "is_senior",       # yes / no
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CONTRACT_TYPES = ["month_to_month", "one_year", "two_year"]
PAYMENT_METHODS = ["card", "bank_transfer", "electronic_check", "mailed_check"]
YES_NO = ["yes", "no"]


def generate_dataset(
    n_samples: int | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Create a synthetic but realistic customer-churn dataset.

    Churn ("the customer leaves") is driven by a hidden logistic relationship:
    short tenure, month-to-month contracts, high bills and lots of support
    tickets all push the probability of churn up. That gives the model real
    signal to learn, while keeping everything reproducible from a seed.
    """
    n = n_samples or settings.n_samples
    rng = np.random.default_rng(random_state or settings.random_state)

    tenure = rng.integers(0, 72, size=n)
    monthly = rng.normal(70, 30, size=n).clip(15, 200)
    # Total charges roughly tracks tenure * monthly, with noise.
    total = (tenure * monthly * rng.normal(1.0, 0.1, size=n)).clip(0, None)
    tickets = rng.poisson(1.5, size=n)
    age = rng.integers(18, 85, size=n)

    contract = rng.choice(CONTRACT_TYPES, size=n, p=[0.55, 0.25, 0.20])
    payment = rng.choice(PAYMENT_METHODS, size=n)
    internet = rng.choice(YES_NO, size=n, p=[0.8, 0.2])
    senior = np.where(age >= 65, "yes", "no")

    df = pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly.round(2),
            "total_charges": total.round(2),
            "num_support_tickets": tickets,
            "age": age,
            "contract_type": contract,
            "payment_method": payment,
            "has_internet": internet,
            "is_senior": senior,
        }
    )

    # The "true" (hidden) churn logic. Positive weights raise churn risk.
    logit = (
        -1.0
        - 0.04 * df["tenure_months"]
        + 0.015 * df["monthly_charges"]
        + 0.35 * df["num_support_tickets"]
        + np.where(df["contract_type"] == "month_to_month", 1.1, 0.0)
        + np.where(df["payment_method"] == "electronic_check", 0.5, 0.0)
        + np.where(df["is_senior"] == "yes", 0.3, 0.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    df[TARGET] = (rng.random(n) < prob).astype(int)

    return df


def save_dataset(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Write the dataset to CSV (so it can be versioned / inspected)."""
    out = path or settings.raw_data_path
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the dataset from CSV, generating + saving it if it doesn't exist."""
    src = path or settings.raw_data_path
    if not src.exists():
        df = generate_dataset()
        save_dataset(df, src)
        return df
    return pd.read_csv(src)


def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train/test feature matrices (X) and target vectors (y).

    ``stratify`` keeps the same churn rate in both splits so the test set is a
    fair mirror of the training set.
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )
