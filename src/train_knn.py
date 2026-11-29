"""Task C: "matches that looked like this one" via KNN nearest neighbours.

For each checkpoint over, situations are compared on scaled SIMILARITY_FEATURES (scaling matters:
otherwise "runs" in the hundreds would swamp "wickets" in single digits).
k is chosen on the validation season: predict each validation situation's final score as the mean of
its k nearest training situations, and pick the k with the lowest RMSE (plot saved). The test seasons
are then used once, with neighbours from train + validation.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from plot_style import LEATHER
from config import FIGURES_DIR, FORMATS, MODELS_DIR, PROCESSED_DIR, format_dir
from evaluate import regression_metrics, save_results, time_split
from features import SIMILARITY_FEATURES, TARGET_A

K_VALUES = [1, 3, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100]
DISPLAY_COLUMNS = ["date", "season", "competition", "venue", "batting_team", "bowling_team", "checkpoint_over",
                   "runs_so_far", "wickets_lost", "runs_last_5_overs", "final_score_inn1", "winner",
                   "result_type", "chasing_team_won"]


def fit_index(reference: pd.DataFrame) -> dict:
    """Scaler + neighbour index per checkpoint over (only compare situations at the same over)."""
    index = {}
    for over, ref in reference.groupby("checkpoint_over"):
        scaler = StandardScaler().fit(ref[SIMILARITY_FEATURES])
        nn = NearestNeighbors(n_neighbors=max(K_VALUES)).fit(scaler.transform(ref[SIMILARITY_FEATURES]))
        index[over] = {"scaler": scaler, "nn": nn, "ref": ref[DISPLAY_COLUMNS].reset_index(drop=True)}
    return index


def neighbour_predictions(index: dict, queries: pd.DataFrame, k: int) -> pd.DataFrame:
    """Mean final score and chaser-win share of the k nearest past situations, for each query row."""
    out = []
    for over, q in queries.groupby("checkpoint_over"):
        part = index[over]
        _, idx = part["nn"].kneighbors(part["scaler"].transform(q[SIMILARITY_FEATURES]), n_neighbors=k)
        ref = part["ref"]
        out.append(pd.DataFrame({
            "pred_score": ref[TARGET_A].to_numpy()[idx].mean(axis=1),
            "pred_chaser_win": ref["chasing_team_won"].to_numpy()[idx].mean(axis=1),
        }, index=q.index))
    return pd.concat(out).loc[queries.index]


def evaluate_k(index: dict, queries: pd.DataFrame) -> pd.DataFrame:
    decided = (queries["result_type"] == "normal").to_numpy()
    rows = []
    for k in K_VALUES:
        p = neighbour_predictions(index, queries, k)
        acc = ((p["pred_chaser_win"] >= 0.5).astype(int) == queries["chasing_team_won"]).to_numpy()[decided].mean()
        rows.append({"k": k, **regression_metrics(queries[TARGET_A], p["pred_score"]), "accuracy": acc})
    return pd.DataFrame(rows)


def plot_k(fmt: str, curve: pd.DataFrame, best_k: int) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(curve["k"], curve["rmse"], marker="o")
    ax[0].set(title=f"{fmt} similar situations: final-score RMSE vs k (validation)", xlabel="k", ylabel="RMSE (runs)")
    ax[1].plot(curve["k"], curve["accuracy"], marker="o", color=LEATHER)
    ax[1].set(title="Neighbours' majority result: accuracy vs k (validation)", xlabel="k", ylabel="accuracy")
    for a in ax:
        a.axvline(best_k, color="grey", linestyle="--", label=f"chosen k = {best_k}")
        a.legend()
    fig.tight_layout()
    fig.savefig(format_dir(FIGURES_DIR, fmt) / "taskC_k_curve.png", dpi=120)
    plt.close(fig)


def train_format(fmt: str) -> None:
    df = pd.read_csv(PROCESSED_DIR / f"checkpoints_{fmt}.csv").dropna(subset=SIMILARITY_FEATURES)
    train, valid, test = time_split(df)

    curve = evaluate_k(fit_index(train), valid)
    best_k = int(curve.loc[curve["rmse"].idxmin(), "k"])
    plot_k(fmt, curve, best_k)
    print(f"\n===== {fmt} =====")
    print(curve.round(3).to_string(index=False))
    print(f"Chosen k = {best_k}")

    test_pred = neighbour_predictions(fit_index(pd.concat([train, valid])), test, best_k)
    decided = test["result_type"] == "normal"
    test_acc = ((test_pred["pred_chaser_win"] >= 0.5).astype(int) == test["chasing_team_won"])[decided].mean()
    metrics = regression_metrics(test[TARGET_A], test_pred["pred_score"])
    save_results([{"model": f"KNN similar situations (k={best_k})", "split": "test", "checkpoint": "all",
                   **metrics, "accuracy": test_acc}], task="C", fmt=fmt)
    print(f"TEST: mean of {best_k} neighbours' final score -> MAE {metrics['mae']:.1f}, "
          f"RMSE {metrics['rmse']:.1f}; neighbours' majority result accuracy {test_acc:.3f}")

    # The app searches the full history (all seasons): it is a lookup, not a forecast being scored.
    joblib.dump({"k": best_k, "features": SIMILARITY_FEATURES, "index": fit_index(df)},
                format_dir(MODELS_DIR, fmt) / "similar_situations.joblib")


def main() -> None:
    for fmt in FORMATS:
        train_format(fmt)


if __name__ == "__main__":
    main()
