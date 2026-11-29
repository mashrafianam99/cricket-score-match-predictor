"""Task A: predict the final first-innings score from the situation at a checkpoint over.

Run separately per format (T20: after overs 6/10/15; ODI: after overs 10/20/30/40).
Main model: Linear Regression (+ Ridge, Lasso). Compared with Decision Tree and KNN regressors and two
baselines. One model per format is trained on all its checkpoints together; results are per checkpoint.
Tuning: GroupKFold CV on the training seasons. Validation season: model check. Test seasons: used once,
after refitting the chosen settings on train + validation.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from baselines import mean_baseline
from config import FIGURES_DIR, FORMATS, MODELS_DIR, PROCESSED_DIR, SEED, format_dir
from evaluate import plot_k_curve, regression_metrics, save_results, time_split, tune
from features import CATEGORICAL_A, NUMERIC_A, TARGET_A, make_preprocessor

FEATURES = NUMERIC_A + CATEGORICAL_A

# name -> (estimator, hyper-parameter grid, scale numeric features?)
MODELS = {
    "Linear Regression": (LinearRegression(), {}, True),
    "Ridge": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]}, True),
    "Lasso": (Lasso(max_iter=20000), {"model__alpha": [0.01, 0.05, 0.1, 0.5, 1, 2, 5]}, True),
    "Decision Tree Regressor": (DecisionTreeRegressor(random_state=SEED),
                                {"model__max_depth": [3, 4, 5, 6, 8, 10, None],
                                 "model__min_samples_leaf": [1, 5, 10, 20, 50, 100]}, False),
    "KNN Regressor": (KNeighborsRegressor(),
                      {"model__n_neighbors": [3, 5, 9, 15, 21, 31, 41, 51, 75, 101],
                       "model__weights": ["uniform", "distance"]}, True),
}
MODEL_FILES = {name: f"score_{name.lower().replace(' ', '_')}.joblib" for name in MODELS}


def per_checkpoint(model: str, split: str, part: pd.DataFrame, pred, checkpoints: list[int],
                   params: str = "") -> list[dict]:
    rows = []
    for over in [*checkpoints, "all"]:
        mask = np.ones(len(part), bool) if over == "all" else (part["checkpoint_over"] == over).to_numpy()
        rows.append({"model": model, "split": split, "checkpoint": str(over), "params": params,
                     **regression_metrics(part[TARGET_A].to_numpy()[mask], np.asarray(pred)[mask])})
    return rows


def plot_diagnostics(fmt: str, test: pd.DataFrame, pred: np.ndarray, results: pd.DataFrame,
                     checkpoints: list[int]) -> None:
    out = format_dir(FIGURES_DIR, fmt)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(test[TARGET_A], pred, c=test["checkpoint_over"], cmap="scoreboard", s=12, alpha=0.7)
    lims = [test[TARGET_A].min() - 5, test[TARGET_A].max() + 5]
    ax[0].plot(lims, lims, "k--", lw=1)
    ax[0].set(title=f"{fmt} Linear Regression: predicted vs actual (test)",
              xlabel="actual final score", ylabel="predicted")
    for over in checkpoints:
        mask = test["checkpoint_over"] == over
        ax[1].scatter(pred[mask], test[TARGET_A][mask] - pred[mask], s=12, alpha=0.6, label=f"over {over}")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(title="Residuals (actual - predicted)", xlabel="predicted", ylabel="residual (runs)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "taskA_pred_vs_actual_residuals.png", dpi=120)
    plt.close(fig)

    test_rows = results[(results["split"] == "test") & (results["checkpoint"] != "all")]
    pivot = test_rows.pivot(index="checkpoint", columns="model", values="mae").loc[[str(c) for c in checkpoints]]
    ax = pivot.plot.bar(figsize=(10, 4.5), rot=0)
    ax.set(title=f"{fmt} Task A test MAE by checkpoint (lower is better)", xlabel="after over", ylabel="MAE (runs)")
    ax.legend(fontsize=8, ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "taskA_mae_by_checkpoint.png", dpi=120)
    plt.close(ax.figure)


def train_format(fmt: str, checkpoints: list[int]) -> None:
    df = pd.read_csv(PROCESSED_DIR / f"checkpoints_{fmt}.csv")
    train, valid, test = time_split(df)
    dev = pd.concat([train, valid])  # train + validation, for the final refit before the test
    print(f"\n===== {fmt} ===== rows: train {len(train)}, valid {len(valid)}, test {len(test)}")

    rows = []
    for split, part, fit_on in [("valid", valid, train), ("test", test, dev)]:
        rows += per_checkpoint("Mean baseline", split, part, mean_baseline(fit_on[TARGET_A], len(part)), checkpoints)
        rows += per_checkpoint("Run-rate projection", split, part, part["runrate_projection"], checkpoints)

    linear_test_pred = None
    for name, (estimator, grid, scale) in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor(NUMERIC_A, CATEGORICAL_A, scale)), ("model", estimator)])
        best, search = tune(pipe, grid, train[FEATURES], train[TARGET_A], train["match_id"],
                            "neg_mean_absolute_error")
        params = str(search.best_params_) if search else ""
        rows += per_checkpoint(name, "valid", valid, best.predict(valid[FEATURES]), checkpoints, params)
        final = clone(best).fit(dev[FEATURES], dev[TARGET_A])
        test_pred = final.predict(test[FEATURES])
        rows += per_checkpoint(name, "test", test, test_pred, checkpoints, params)
        joblib.dump(final, format_dir(MODELS_DIR, fmt) / MODEL_FILES[name])
        if name == "Linear Regression":
            linear_test_pred = test_pred
        if name == "KNN Regressor":
            plot_k_curve(search, "CV MAE (runs)", format_dir(FIGURES_DIR, fmt) / "taskA_knn_k_curve.png", negate=True)
        print(f"{name}: {params or 'no tuning'}")

    results = save_results(rows, task="A", fmt=fmt)
    table = results[(results["format"] == fmt) & (results["task"] == "A")]
    plot_diagnostics(fmt, test, linear_test_pred, table, checkpoints)
    test_table = table[table["split"] == "test"]
    print("TEST MAE (runs) by checkpoint:")
    print(test_table.pivot(index="model", columns="checkpoint", values="mae")[[str(c) for c in checkpoints] + ["all"]]
          .round(1).to_string())
    print(test_table[test_table["checkpoint"] == "all"][["model", "mae", "rmse", "r2"]].round(3).to_string(index=False))


def main() -> None:
    for fmt, spec in FORMATS.items():
        train_format(fmt, spec["checkpoints"])


if __name__ == "__main__":
    main()
