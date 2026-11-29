"""Shared evaluation: time-based split, tuning with GroupKFold, metrics, results table, k plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold

import plot_style  # noqa: F401  (Scoreboard chart theme)
from config import RESULTS_CSV, TEST_SEASONS, TRAIN_END_SEASON, VALID_SEASONS

N_FOLDS = 5


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on older seasons, validate on the next, test on the most recent: no peeking at the future."""
    return (df[df["season"] <= TRAIN_END_SEASON],
            df[df["season"].isin(VALID_SEASONS)],
            df[df["season"].isin(TEST_SEASONS)])


def tune(pipeline, grid: dict, X, y, groups, scoring: str):
    """Grid search on the training period only. GroupKFold keeps all checkpoint rows of one match
    in the same fold, so the model is never validated on a match it already saw."""
    if not grid:
        return clone(pipeline).fit(X, y), None
    search = GridSearchCV(pipeline, grid, cv=GroupKFold(n_splits=N_FOLDS), scoring=scoring, n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": r2_score(y_true, y_pred)}


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_proba)}


def save_results(rows: list[dict], task: str, fmt: str) -> pd.DataFrame:
    """Replace this format+task's rows in reports/results.csv, keeping all other rows."""
    new = pd.DataFrame(rows).assign(format=fmt, task=task)
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        if "format" in old.columns:  # files from before formats existed are simply replaced
            keep = old[(old["format"] != fmt) | (old["task"] != task)]
            new = pd.concat([keep, new], ignore_index=True)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(RESULTS_CSV, index=False)
    return new


def plot_k_curve(search: GridSearchCV, score_label: str, path, negate: bool = False) -> None:
    """Cross-validated score vs k, one line per weighting: shows why the chosen k was picked."""
    cv = pd.DataFrame(search.cv_results_)
    cv["k"] = cv["param_model__n_neighbors"].astype(int)
    cv["score"] = -cv["mean_test_score"] if negate else cv["mean_test_score"]
    other = [c for c in cv.columns if c.startswith("param_model__") and c != "param_model__n_neighbors"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, g in cv.groupby(other) if other else [("", cv)]:
        best_per_k = g.groupby("k")["score"].min() if negate else g.groupby("k")["score"].max()
        ax.plot(best_per_k.index, best_per_k.values, marker="o", label=str(label))
    best_k = search.best_params_["model__n_neighbors"]
    ax.axvline(best_k, color="grey", linestyle="--", label=f"chosen k = {best_k}")
    ax.set(xlabel="k (number of neighbours)", ylabel=score_label, title=f"{score_label} vs k ({N_FOLDS}-fold CV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
