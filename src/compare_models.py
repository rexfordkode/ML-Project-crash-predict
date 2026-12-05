"""Compare all models on the 2022 validation year.

Run from the repo root:
    python -m src.compare_models

Steps:
    1. Fit majority class, logistic regression, random forest and XGBoost on
       2016-2021 and score them on 2022 (model settings match src/train.py).
    2. Choose each model's decision threshold on 2022 (highest F1).
    3. Refit without the vehicle type features to see how much they add.
    4. Error analysis for the best model: pedestrian vs cyclist, daylight vs dark.

Writes (all validation 2022):
    results/model_comparison_validation_2022.csv
    results/vehicle_type_comparison_2022.csv
    results/error_analysis_validation_2022.csv
    results/figures/pr_curves_validation_2022.png
    results/figures/confusion_matrices_validation_2022.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.evaluate import (
    CATEGORICAL, FEATURES, NUMERIC, SEED, VEHICLE_FEATURES,
    best_f1_threshold, compute_metrics, load_data, metrics_by_group, split_by_year,
)

RESULTS_DIR = "results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

PERSON_TYPE = {5: "Pedestrian", 6: "Cyclist"}
LIGHT = {1: "Daylight", 2: "Dark", 3: "Dark", 6: "Dark", 4: "Dawn/dusk", 5: "Dawn/dusk"}


def make_pipeline(model, features):
    numeric = [c for c in NUMERIC if c in features]
    categorical = [c for c in CATEGORICAL if c in features]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def make_models(features):
    """Same settings as the baselines and src/train.py."""
    return {
        "Logistic regression": make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
            features),
        "Random forest": make_pipeline(
            RandomForestClassifier(n_estimators=500, max_depth=20, min_samples_leaf=5,
                                   class_weight="balanced", random_state=SEED),
            features),
        "XGBoost": make_pipeline(
            XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.01,
                          scale_pos_weight=3, random_state=SEED),
            features),
    }


def fit_and_score(models, train, val, features):
    scores = {}
    for name, model in models.items():
        print(f"  fitting {name}...")
        model.fit(train[features], train["target"])
        scores[name] = model.predict_proba(val[features])[:, 1]
    return scores


def main():
    df = load_data()
    train, val = split_by_year(df)
    y_val = val["target"]
    os.makedirs(FIG_DIR, exist_ok=True)

    # All models with all features; threshold chosen on validation.
    print("All features:")
    majority = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train["target"])
    scores = {"Majority class": majority.predict_proba(val[FEATURES])[:, 1]}
    scores.update(fit_and_score(make_models(FEATURES), train, val, FEATURES))

    rows, thresholds = [], {}
    for name, s in scores.items():
        default = compute_metrics(y_val, s, 0.5)
        rows.append({"model": name, "threshold_type": "default 0.5", **default})
        if name != "Majority class":
            thresholds[name] = best_f1_threshold(y_val, s)
            tuned = compute_metrics(y_val, s, thresholds[name])
            rows.append({"model": name, "threshold_type": "best F1 on validation", **tuned})
    comparison = pd.DataFrame(rows).round(3)
    comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison_validation_2022.csv"),
                      index=False)

    # Best model = highest validation PR-AUC.
    best_name = max(thresholds, key=lambda n: compute_metrics(y_val, scores[n])["pr_auc"])
    best_threshold = thresholds[best_name]

    # PR curves.
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in scores.items():
        if name != "Majority class":
            PrecisionRecallDisplay.from_predictions(y_val, s, name=name, ax=ax)
    ax.axhline(y_val.mean(), linestyle="--", color="grey",
               label=f"Majority class (base rate {y_val.mean():.3f})")
    ax.set_title("Precision-recall curves, validation 2022")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pr_curves_validation_2022.png"), dpi=150)
    plt.close(fig)

    # Confusion matrices at each model's chosen threshold.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, t) in zip(axes, thresholds.items()):
        y_pred = (scores[name] >= t).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_val, y_pred, display_labels=["Not serious", "Serious/fatal"],
            colorbar=False, ax=ax)
        ax.set_title(f"{name} (threshold {t:.2f})")
    fig.suptitle("Confusion matrices, validation 2022")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrices_validation_2022.png"), dpi=150)
    plt.close(fig)

    # Same models without vehicle type features.
    print("Without vehicle type features:")
    no_veh = [f for f in FEATURES if f not in VEHICLE_FEATURES]
    scores_no_veh = fit_and_score(make_models(no_veh), train, val, no_veh)
    veh_rows = []
    for name in scores_no_veh:
        with_veh = compute_metrics(y_val, scores[name])
        without = compute_metrics(y_val, scores_no_veh[name])
        veh_rows.append({
            "model": name,
            "pr_auc_with_vehicle": with_veh["pr_auc"],
            "pr_auc_without_vehicle": without["pr_auc"],
            "pr_auc_change": with_veh["pr_auc"] - without["pr_auc"],
            "roc_auc_with_vehicle": with_veh["roc_auc"],
            "roc_auc_without_vehicle": without["roc_auc"],
        })
    vehicle = pd.DataFrame(veh_rows).round(3)
    vehicle.to_csv(os.path.join(RESULTS_DIR, "vehicle_type_comparison_2022.csv"), index=False)

    # Error analysis for the best model.
    groups = val.assign(person_type=val["PER_TYP"].map(PERSON_TYPE),
                        light=val["LGT_COND"].map(LIGHT))
    errors = pd.concat([
        metrics_by_group(groups, scores[best_name], "person_type", best_threshold)
            .assign(split_by="Person type"),
        metrics_by_group(groups, scores[best_name], "light", best_threshold)
            .assign(split_by="Light condition"),
    ])
    errors.insert(0, "model", best_name)
    errors = errors[["model", "split_by"] + [c for c in errors.columns
                                             if c not in ("model", "split_by")]].round(3)
    errors.to_csv(os.path.join(RESULTS_DIR, "error_analysis_validation_2022.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"\nTrain rows: {len(train)}  Validation (2022) rows: {len(val)}  "
          f"serious/fatal: {y_val.mean():.1%}\n")
    print(comparison.to_string(index=False))
    print(f"\nBest model on validation PR-AUC: {best_name} (threshold {best_threshold:.3f})")
    print("\nVehicle type features (association only, not causal):")
    print(vehicle.to_string(index=False))
    print("\nError analysis:")
    print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
