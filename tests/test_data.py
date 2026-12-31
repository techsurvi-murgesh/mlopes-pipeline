"""Tests for data generation and splitting.

WHY TESTS MATTER IN MLOps
-------------------------
ML code fails in quiet ways: a column gets renamed, a split leaks data, the
target disappears. Tests catch these before they reach production and are what
let a CI pipeline (GitHub Actions) block a bad change automatically.
"""

from churn.data import (
    FEATURES,
    TARGET,
    generate_dataset,
    split_dataset,
)


def test_generated_dataset_has_expected_columns():
    df = generate_dataset(n_samples=200, random_state=0)
    for column in FEATURES + [TARGET]:
        assert column in df.columns
    assert len(df) == 200


def test_generation_is_reproducible():
    # Same seed -> identical data. This is the reproducibility guarantee.
    a = generate_dataset(n_samples=100, random_state=123)
    b = generate_dataset(n_samples=100, random_state=123)
    assert a.equals(b)


def test_target_is_binary():
    df = generate_dataset(n_samples=500, random_state=0)
    assert set(df[TARGET].unique()).issubset({0, 1})
    # The dataset should contain both classes to be learnable.
    assert df[TARGET].nunique() == 2


def test_split_shapes_add_up():
    df = generate_dataset(n_samples=1000, random_state=0)
    X_train, X_test, y_train, y_test = split_dataset(df)
    assert len(X_train) + len(X_test) == len(df)
    assert list(X_train.columns) == FEATURES
    assert len(y_test) == len(X_test)
