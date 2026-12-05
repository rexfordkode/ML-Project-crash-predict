"""Final model scored ONCE on the 2023 test set.

Run from the repo root, only after model selection is finished:
    python -m src.run_final_test

Uses the model and threshold chosen on validation in src/compare_models.py:
XGBoost trained on 2016-2021, with the best-F1 threshold from 2022.
Refuses to run again if the 2023 results file already exists.

Writes:
    results/final_test_2023.csv
    results/error_analysis_test_2023.csv
    results/figures/pr_curve_test_2023.png
    results/figures/confusion_matrix_test_2023.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from src.compare_models import FIG_DIR, LIGHT, PERSON_TYPE, RESULTS_DIR, make_models
from src.evaluate import (
    FEATURES, best_f1_threshold, compute_metrics, load_data, metrics_by_group,
    split_by_year,
)

FINAL_MODEL = "XGBoost"
OUTPUT = os.path.join(RESULTS_DIR, "final_test_2023.csv")


def main():
    if os.path.exists(OUTPUT):
        sys.exit(f"{OUTPUT} already exists. The test set is used only once.")

    df = load_data()
    train, val, test = split_by_year(df, include_test=True)

    model = make_models(FEATURES)[FINAL_MODEL]
    model.fit(train[FEATURES], train["target"])

    # Threshold comes from validation only.
    threshold = best_f1_threshold(val["target"], model.predict_proba(val[FEATURES])[:, 1])

    y_test = test["target"]
    scores = model.predict_proba(test[FEATURES])[:, 1]

    results = pd.DataFrame([
        {"model": "Majority class", **compute_metrics(y_test, [0.0] * len(y_test))},
        {"model": FINAL_MODEL, **compute_metrics(y_test, scores, threshold)},
    ]).round(3)
    os.makedirs(FIG_DIR, exist_ok=True)
    results.to_csv(OUTPUT, index=False)

    groups = test.assign(person_type=test["PER_TYP"].map(PERSON_TYPE),
                         light=test["LGT_COND"].map(LIGHT))
    errors = pd.concat([
        metrics_by_group(groups, scores, "person_type", threshold).assign(split_by="Person type"),
        metrics_by_group(groups, scores, "light", threshold).assign(split_by="Light condition"),
    ])
    errors.insert(0, "model", FINAL_MODEL)
    errors = errors[["model", "split_by"] + [c for c in errors.columns
                                             if c not in ("model", "split_by")]].round(3)
    errors.to_csv(os.path.join(RESULTS_DIR, "error_analysis_test_2023.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, scores, name=FINAL_MODEL, ax=ax)
    ax.axhline(y_test.mean(), linestyle="--", color="grey",
               label=f"Majority class (base rate {y_test.mean():.3f})")
    ax.set_title("Precision-recall curve, test 2023")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pr_curve_test_2023.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (scores >= threshold).astype(int),
        display_labels=["Not serious", "Serious/fatal"], colorbar=False, ax=ax)
    ax.set_title(f"{FINAL_MODEL}, test 2023 (threshold {threshold:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrix_test_2023.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(f"Test (2023) rows: {len(test)}  serious/fatal: {y_test.mean():.1%}  "
          f"threshold (from validation): {threshold:.3f}\n")
    print(results.to_string(index=False))
    print("\nError analysis:")
    print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
