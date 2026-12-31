"""Data-drift monitoring with Evidently.

WHY THIS FILE EXISTS
--------------------
A model is trained on a snapshot of the world. The world then moves on: prices
change, a marketing campaign brings in younger customers, a bug starts sending
malformed data. The model's inputs stop looking like its training data — this
is "data drift" — and accuracy quietly rots even though nothing crashes.

You cannot catch this by staring at latency graphs. You have to compare the
*distribution* of recent production data against the training data. Evidently
(open source) does exactly that and renders a shareable HTML report that flags
which columns have drifted.

Run it with:  python monitoring/drift_report.py
Then open:    monitoring/drift_report.html

Here we simulate drift so you can see the report light up. In production you'd
pass real recent data as the "current" dataset instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Make the `churn` package importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.data import FEATURES, generate_dataset  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "drift_report.html"


def main() -> None:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        print("Evidently is not installed. Run: pip install evidently")
        raise

    # Reference = the distribution the model was trained on.
    reference = generate_dataset(n_samples=4000, random_state=42)[FEATURES]

    # Current = simulated recent production data, deliberately shifted:
    #   bills creep up, customers skew younger, more support tickets.
    current = generate_dataset(n_samples=4000, random_state=7)[FEATURES].copy()
    rng = np.random.default_rng(0)
    current["monthly_charges"] = (current["monthly_charges"] * 1.3).clip(15, 200)
    current["age"] = (current["age"] - 12).clip(18, 120)
    current["num_support_tickets"] = current["num_support_tickets"] + rng.integers(
        0, 3, size=len(current)
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(str(OUTPUT))
    print(f"Drift report written to {OUTPUT}")
    print("Open it in a browser to see which features drifted.")


if __name__ == "__main__":
    main()
