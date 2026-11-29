"""Task B: at the innings break, does the chasing team win? Run separately per format.

Main model: Decision Tree Classifier. Compared with KNN, Logistic Regression and baselines.
Same protocol as Task A: tune with GroupKFold CV on training seasons, check on validation season,
refit on train + validation, evaluate once on the test seasons.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from plot_style import LEATHER, PITCH
from baselines import always_chasing_wins, majority_class
from config import FIGURES_DIR, FORMATS, MODELS_DIR, PROCESSED_DIR, ROOT, SEED, format_dir
from evaluate import classification_metrics, plot_k_curve, save_results, time_split, tune
from features import CATEGORICAL_B, NUMERIC_B, TARGET_B, make_preprocessor

FEATURES = NUMERIC_B + CATEGORICAL_B
SUSPICIOUS_ACCURACY = 0.85  # T20/ODI outcomes are noisy; above this, suspect leakage before celebrating

MODELS = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"model__max_depth": [2, 3, 4, 5, 6, 8, None],
                       "model__min_samples_split": [2, 10, 20, 50],
                       "model__min_samples_leaf": [1, 5, 10, 20, 50],
                       "model__criterion": ["gini", "entropy"]}, False),
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 9, 15, 21, 31, 41, 51, 75, 101, 151],
             "model__weights": ["uniform", "distance"],
             "model__metric": ["euclidean", "manhattan"]}, True),
    "Logistic Regression": (LogisticRegression(max_iter=2000), {"model__C": [0.001, 0.01, 0.1, 1, 10]}, True),
}
MODEL_FILES = {"Decision Tree": "win_decision_tree.joblib", "KNN": "win_knn.joblib",
               "Logistic Regression": "win_logistic_regression.joblib"}


def tree_rules_path(fmt: str):
    return ROOT / "reports" / f"tree_rules_{fmt}.txt"


def baseline_rows(split: str, part: pd.DataFrame, fit_on: pd.DataFrame) -> list[dict]:
    y = part[TARGET_B]
    preds = {"Majority-class baseline": majority_class(fit_on[TARGET_B], len(part)),
             "Always-chaser-wins baseline": always_chasing_wins(len(part)),
             "Toss-winner-wins baseline": part["toss_winner_is_chasing_team"].to_numpy()}
    return [{"model": name, "split": split, **classification_metrics(y, p, p)} for name, p in preds.items()]


def recolor_tree_nodes(nodes) -> None:
    """sklearn fills nodes orange/blue; repaint them leather (chaser loses) / pitch (chaser wins), same strength."""
    for node in nodes:
        box = node.get_bbox_patch()
        if box is None or "class = " not in node.get_text():
            continue
        strength = 1 - min(box.get_facecolor()[:3])  # sklearn blends the class colour with white
        base = to_rgb(PITCH if "chaser wins" in node.get_text() else LEATHER)
        box.set_facecolor([1 - strength * (1 - c) for c in base])
        if strength > 0.7:
            node.set_color("white")


def explain_tree(fmt: str, tree_pipeline: Pipeline) -> None:
    out = format_dir(FIGURES_DIR, fmt)
    prep, tree = tree_pipeline["prep"], tree_pipeline["model"]
    names = list(prep.get_feature_names_out())

    fig, ax = plt.subplots(figsize=(22, 9))
    nodes = plot_tree(tree, feature_names=names, class_names=["chaser loses", "chaser wins"], max_depth=3,
                      filled=True, rounded=True, fontsize=8, impurity=False, proportion=True, ax=ax)
    recolor_tree_nodes(nodes)
    ax.set_title(f"{fmt} decision tree for chasing-team win (top 3 levels)")
    fig.savefig(out / "taskB_tree.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    importance = pd.Series(tree.feature_importances_, index=names).sort_values()
    importance = importance[importance > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=ax)
    ax.set(title=f"{fmt} decision tree feature importance (Task B)", xlabel="importance (impurity decrease)")
    fig.tight_layout()
    fig.savefig(out / "taskB_tree_importance.png", dpi=120)
    plt.close(fig)

    rules = export_text(tree, feature_names=names, max_depth=6, decimals=2, show_weights=True)
    tree_rules_path(fmt).write_text(rules, encoding="utf-8")
    print("Tree feature importance:", importance.sort_values(ascending=False).round(3).to_dict())


def plot_test_curves(fmt: str, fitted: dict, test: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(fitted) + 1, figsize=(5 * (len(fitted) + 1), 4.5))
    for ax, (name, model) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_estimator(model, test[FEATURES], test[TARGET_B], ax=ax, colorbar=False,
                                              display_labels=["chaser lost", "chaser won"], cmap="scoreboard")
        ax.set_title(f"{fmt} {name}")
        ax.grid(False)  # the style's grid would cut through the matrix cells
        RocCurveDisplay.from_estimator(model, test[FEATURES], test[TARGET_B], ax=axes[-1], name=name)
    axes[-1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[-1].set_title("ROC curves (test)")
    fig.tight_layout()
    fig.savefig(format_dir(FIGURES_DIR, fmt) / "taskB_confusion_roc.png", dpi=120)
    plt.close(fig)


def train_format(fmt: str) -> None:
    df = pd.read_csv(PROCESSED_DIR / f"innings_break_{fmt}.csv")
    train, valid, test = time_split(df)
    dev = pd.concat([train, valid])
    print(f"\n===== {fmt} ===== matches: train {len(train)}, valid {len(valid)}, test {len(test)}; "
          f"chaser win rate train {train[TARGET_B].mean():.1%}, test {test[TARGET_B].mean():.1%}")

    rows = baseline_rows("valid", valid, train) + baseline_rows("test", test, dev)
    fitted = {}
    for name, (estimator, grid, scale) in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor(NUMERIC_B, CATEGORICAL_B, scale)), ("model", estimator)])
        best, search = tune(pipe, grid, train[FEATURES], train[TARGET_B], train["match_id"], "roc_auc")
        params = str(search.best_params_)
        final = clone(best).fit(dev[FEATURES], dev[TARGET_B])
        fitted[name] = final
        joblib.dump(final, format_dir(MODELS_DIR, fmt) / MODEL_FILES[name])
        for split, part, model in [("valid", valid, best), ("test", test, final)]:
            proba = model.predict_proba(part[FEATURES])[:, 1]
            metrics = classification_metrics(part[TARGET_B], (proba >= 0.5).astype(int), proba)
            rows.append({"model": name, "split": split, "params": params, **metrics})
            if metrics["accuracy"] > SUSPICIOUS_ACCURACY:
                print(f"WARNING: {name} {split} accuracy {metrics['accuracy']:.2f} is suspiciously high; check leakage")
        if name == "KNN":
            plot_k_curve(search, "CV ROC-AUC", format_dir(FIGURES_DIR, fmt) / "taskB_knn_k_curve.png")
        print(f"{name}: {params} (CV ROC-AUC {search.best_score_:.3f})")

    explain_tree(fmt, fitted["Decision Tree"])
    plot_test_curves(fmt, fitted, test)
    results = save_results(rows, task="B", fmt=fmt)
    cols = ["model", "split", "accuracy", "precision", "recall", "f1", "roc_auc"]
    print(results[(results["format"] == fmt) & (results["task"] == "B")][cols].round(3).to_string(index=False))


def main() -> None:
    for fmt in FORMATS:
        train_format(fmt)


if __name__ == "__main__":
    main()
