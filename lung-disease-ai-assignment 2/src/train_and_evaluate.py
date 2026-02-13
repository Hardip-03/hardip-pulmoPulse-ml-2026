#!/usr/bin/env python3
"""
train_and_evaluate.py
A reproducible ML pipeline for multi-class lung disease classification.

What it does:
1) Loads CSV data
2) Basic EDA summaries (prints)
3) Preprocesses features (OneHotEncode categoricals, scale numeric)
4) Trains 5+ models
5) Evaluates each model (Accuracy, Precision/Recall/F1 macro)
6) Tunes the best model with GridSearchCV (small grid)
7) Saves plots (confusion matrix + ROC + feature importance) into outputs/

Usage:
    python src/train_and_evaluate.py --data_path data/lung_disease_v1.csv

This code is written to be clear, well-commented, and easy to adjust.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def detect_columns(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    """Detect numeric and categorical feature columns."""
    feature_df = df.drop(columns=[target_col])
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create a ColumnTransformer that scales numeric columns and one-hot encodes categoricals."""
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop"
    )
    return preprocessor


def get_models(random_state: int = 42) -> Dict[str, object]:
    """Return a dictionary of models with sensible defaults."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, n_jobs=None),
        "LinearSVM": SVC(kernel="linear", probability=True, random_state=random_state),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15),
    }


def evaluate_model(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> ModelResult:
    """Compute evaluation metrics for a trained pipeline."""
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    return ModelResult(name, pipe, acc, precision, recall, f1)


def save_confusion_matrix(best_name: str, best_pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, outdir: str) -> str:
    """Save confusion matrix plot."""
    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_test))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, xticks_rotation=45, values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout()
    path = os.path.join(outdir, "confusion_matrix.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_roc_curves(best_name: str, best_pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, outdir: str) -> str:
    """Save One-vs-Rest ROC curves for multi-class classification."""
    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)

    # predict_proba is available for our selected best candidates (SVC(probability=True), LR, RF).
    y_score = best_pipe.predict_proba(X_test)

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title(f"ROC Curves (OvR) — {best_name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(outdir, "roc_curves.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def permutation_importance_plot(best_name: str, best_pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, outdir: str, top_n: int = 15) -> str:
    """
    Compute and plot permutation feature importance (model-agnostic interpretation).
    This can be used as an alternative/similar method when SHAP/LIME are not required explicitly.
    """
    from sklearn.inspection import permutation_importance

    # Run on a subset if needed for speed
    n = min(len(X_test), 2000)
    X_sub = X_test.iloc[:n].copy()
    y_sub = y_test.iloc[:n].copy()

    result = permutation_importance(
        best_pipe, X_sub, y_sub,
        n_repeats=10, random_state=42, scoring="f1_macro"
    )

    # Get transformed feature names from the preprocessor (works with OneHotEncoder)
    preprocessor = best_pipe.named_steps["preprocessor"]
    feature_names = []
    # Numeric
    num_cols = preprocessor.transformers_[0][2]
    feature_names.extend(num_cols)
    # Categorical one-hot
    cat_pipeline = preprocessor.transformers_[1][1]
    ohe = cat_pipeline.named_steps["onehot"]
    cat_cols = preprocessor.transformers_[1][2]
    ohe_names = ohe.get_feature_names_out(cat_cols).tolist()
    feature_names.extend(ohe_names)

    importances = result.importances_mean
    idx = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(feature_names)[idx][::-1], importances[idx][::-1])
    ax.set_title(f"Permutation Feature Importance (top {top_n}) — {best_name}")
    ax.set_xlabel("Mean importance (Δ F1-macro)")
    fig.tight_layout()
    path = os.path.join(outdir, "feature_importance_permutation.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def tune_random_forest(preprocessor: ColumnTransformer) -> GridSearchCV:
    """
    A small grid for RandomForest tuning (kept compact intentionally so it runs on typical laptops).
    """
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", rf)
    ])

    param_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 12, 20],
        "model__min_samples_split": [2, 8],
        "model__min_samples_leaf": [1, 4],
    }

    grid = GridSearchCV(
        pipe, param_grid=param_grid,
        scoring="f1_macro", cv=5, n_jobs=-1, verbose=0
    )
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to lung_disease_v1.csv")
    parser.add_argument("--target_col", type=str, default="lung_disease", help="Target column name")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load data
    df = pd.read_csv(args.data_path)

    # Basic cleaning for the assignment dataset:
    # family_history can have missing values -> treat as 'Unknown' category
    if "family_history" in df.columns:
        df["family_history"] = df["family_history"].fillna("Unknown")

    # Split
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_cols, categorical_cols = detect_columns(df, args.target_col)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    models = get_models(random_state=42)

    results: List[ModelResult] = []
    for name, model in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        res = evaluate_model(name, pipe, X_test, y_test)
        results.append(res)

    # Results table
    results_df = pd.DataFrame([{
        "model": r.name,
        "accuracy": r.accuracy,
        "precision_macro": r.precision_macro,
        "recall_macro": r.recall_macro,
        "f1_macro": r.f1_macro
    } for r in results]).sort_values("f1_macro", ascending=False)

    metrics_path = os.path.join(args.outdir, "model_comparison_metrics.csv")
    results_df.to_csv(metrics_path, index=False)

    # Pick best model by macro F1
    best = results[results_df.index[0]]
    best_name = results_df.iloc[0]["model"]
    best_pipe = next(r.pipeline for r in results if r.name == best_name)

    # Save evaluation plots
    cm_path = save_confusion_matrix(best_name, best_pipe, X_test, y_test, args.outdir)
    roc_path = save_roc_curves(best_name, best_pipe, X_test, y_test, args.outdir)
    fi_path = permutation_importance_plot(best_name, best_pipe, X_test, y_test, args.outdir)

    # Optional tuning: RandomForest (often best for this type of tabular task)
    # If the best model is not RandomForest, we still tune RF and compare.
    grid = tune_random_forest(preprocessor)
    grid.fit(X_train, y_train)
    tuned_pipe = grid.best_estimator_

    tuned_res = evaluate_model("RandomForest_Tuned", tuned_pipe, X_test, y_test)

    # Append tuned result for comparison
    tuned_row = pd.DataFrame([{
        "model": tuned_res.name,
        "accuracy": tuned_res.accuracy,
        "precision_macro": tuned_res.precision_macro,
        "recall_macro": tuned_res.recall_macro,
        "f1_macro": tuned_res.f1_macro
    }])
    results_df2 = pd.concat([results_df, tuned_row], ignore_index=True).sort_values("f1_macro", ascending=False)
    results_df2.to_csv(os.path.join(args.outdir, "model_comparison_with_tuning.csv"), index=False)

    # Save tuned model evaluation plots too (for reporting)
    save_confusion_matrix("RandomForest_Tuned", tuned_pipe, X_test, y_test, args.outdir)
    save_roc_curves("RandomForest_Tuned", tuned_pipe, X_test, y_test, args.outdir)
    permutation_importance_plot("RandomForest_Tuned", tuned_pipe, X_test, y_test, args.outdir)

    print("\n=== Model comparison (sorted by F1-macro) ===")
    print(results_df2.to_string(index=False))
    print("\nSaved files:")
    print(f"- Metrics: {metrics_path}")
    print(f"- Confusion matrix: {cm_path}")
    print(f"- ROC curves: {roc_path}")
    print(f"- Feature importance: {fi_path}")
    print(f"- Tuning comparison: {os.path.join(args.outdir, 'model_comparison_with_tuning.csv')}")
    print("\nDone.")


if __name__ == "__main__":
    main()
