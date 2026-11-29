"""Load saved models and predict for one new match situation. Used by the Streamlit app.

History statistics (venue average, team form, strength, head-to-head) are computed "as of today"
from all matches in the data, with the same definitions as in training (features.history_sources).
"""
import joblib
import numpy as np
import pandas as pd

from baselines import runrate_projection
from config import FORMATS, MODELS_DIR, PROCESSED_DIR, RESULTS_CSV
from features import CATEGORICAL_A, CATEGORICAL_B, NUMERIC_A, NUMERIC_B, history_sources, latest_mean

SCORE_MODELS = {"Linear Regression": "score_linear_regression.joblib",
                "Decision Tree Regressor": "score_decision_tree_regressor.joblib",
                "KNN Regressor": "score_knn_regressor.joblib"}
WIN_MODELS = {"Decision Tree": "win_decision_tree.joblib", "KNN": "win_knn.joblib",
              "Logistic Regression": "win_logistic_regression.joblib"}


def overs_to_balls(overs: float) -> int:
    """Cricket notation: 18.3 overs = 18 overs and 3 balls = 111 balls."""
    whole = int(overs)
    balls = int(round((overs - whole) * 10))
    if balls > 5:
        raise ValueError(f"{overs} is not a valid overs value: the part after the dot is balls, 0-5")
    return whole * 6 + balls


def load_all(fmt: str) -> dict:
    """Everything the app needs for one format ("T20" or "ODI"): its matches, history stats and models."""
    all_matches = pd.read_csv(PROCESSED_DIR / "matches_clean.csv")
    matches = all_matches[all_matches["format"] == fmt]
    models = MODELS_DIR / fmt
    results = pd.read_csv(RESULTS_CSV)
    return {
        "format": fmt, **FORMATS[fmt],  # overs, checkpoints, competitions
        "matches": matches,
        "stats": {name: latest_mean(*args) for name, args in history_sources(matches).items()},
        "season": int(matches["season"].max()),
        "score_models": {name: joblib.load(models / f) for name, f in SCORE_MODELS.items()},
        "win_models": {name: joblib.load(models / f) for name, f in WIN_MODELS.items()},
        "similar": joblib.load(models / "similar_situations.joblib"),
        "results": results[results["format"] == fmt],
    }


def recent_teams(matches: pd.DataFrame, competition: str) -> list[str]:
    """Teams that played in the competition's last two seasons (current names)."""
    m = matches[matches["competition"] == competition]
    recent = m[m["season"] >= sorted(m["season"].unique())[-2]]
    return sorted(set(recent["team1"]) | set(recent["team2"]))


def venues(matches: pd.DataFrame, competition: str) -> list[str]:
    """Venues of the competition, most-used first."""
    return list(matches[matches["competition"] == competition]["venue"].value_counts().index)


def _stat(ctx: dict, name: str, key: str, fallback: float) -> float:
    return ctx["stats"][name].get(key, fallback)


def score_features(ctx, competition, venue, batting_team, bowling_team, over, runs, wickets,
                   runs_last_5, wickets_last_5) -> pd.DataFrame:
    comp_avg = ctx["stats"]["competition"][competition]
    balls = over * 6
    crr = runs / balls * 6
    row = {
        "runs_so_far": runs, "wickets_lost": wickets, "balls_bowled": balls,
        "balls_remaining": ctx["overs"] * 6 - balls, "current_run_rate": crr,
        "runrate_projection": runrate_projection(runs, crr, ctx["overs"] * 6 - balls),
        "runs_last_5_overs": runs_last_5, "wickets_last_5_overs": wickets_last_5,
        "venue_avg_first_innings": _stat(ctx, "venue", venue, comp_avg),
        "batting_team_form": _stat(ctx, "batting_form", batting_team, comp_avg),
        "bowling_team_form": _stat(ctx, "bowling_form", bowling_team, comp_avg),
        "season": ctx["season"], "competition": competition, "checkpoint_over": over,
    }
    return pd.DataFrame([row])[NUMERIC_A + CATEGORICAL_A + ["checkpoint_over"]]


def predict_score(ctx, X: pd.DataFrame) -> pd.DataFrame:
    """Each model's prediction plus its test MAE at this checkpoint (used for a +/- range)."""
    res = ctx["results"]
    over = str(int(X["checkpoint_over"].iloc[0]))
    rows = []
    for name, model in ctx["score_models"].items():
        mae = res[(res.task == "A") & (res.split == "test") & (res.model == name) & (res.checkpoint == over)]["mae"]
        rows.append({"model": name, "predicted": float(model.predict(X)[0]), "test_mae": float(mae.iloc[0])})
    mae = res[(res.task == "A") & (res.split == "test") & (res.model == "Run-rate projection") & (res.checkpoint == over)]["mae"]
    rows.append({"model": "Run-rate projection (baseline)", "predicted": float(X["runrate_projection"].iloc[0]),
                 "test_mae": float(mae.iloc[0])})
    return pd.DataFrame(rows)


def win_features(ctx, competition, venue, batting_first, chasing_team, score, wickets, overs_batted,
                 toss_winner, toss_decision) -> pd.DataFrame:
    comp_avg = ctx["stats"]["competition"][competition]
    row = {
        "target": score + 1, "first_innings_wickets_lost": wickets,
        "first_innings_run_rate": score / overs_to_balls(overs_batted) * 6,
        "venue_avg_first_innings": _stat(ctx, "venue", venue, comp_avg),
        "batting_first_team_strength": _stat(ctx, "strength", batting_first, 0.5),
        "chasing_team_strength": _stat(ctx, "strength", chasing_team, 0.5),
        "head_to_head_win_pct": _stat(ctx, "head_to_head", f"{chasing_team} vs {batting_first}", 0.5),
        "toss_winner_is_chasing_team": int(toss_winner == chasing_team),
        "season": ctx["season"], "competition": competition, "toss_decision": toss_decision,
    }
    return pd.DataFrame([row])[NUMERIC_B + CATEGORICAL_B]


def predict_win(ctx, X: pd.DataFrame) -> dict:
    return {name: float(model.predict_proba(X)[0, 1]) for name, model in ctx["win_models"].items()}


def tree_decision_path(ctx, X: pd.DataFrame) -> list[str]:
    """The questions the tree asked for this input, in order, in real units (the tree is unscaled)."""
    pipe = ctx["win_models"]["Decision Tree"]
    prep, tree = pipe["prep"], pipe["model"]
    names = prep.get_feature_names_out()
    xt = np.asarray(prep.transform(X))
    steps = []
    for node in tree.decision_path(xt).indices:
        feature, threshold = tree.tree_.feature[node], tree.tree_.threshold[node]
        if feature < 0:  # leaf
            counts = tree.tree_.value[node][0]
            steps.append(f"Leaf: {counts[1] / counts.sum():.0%} of similar training matches were won by the chaser")
            break
        value = xt[0, feature]
        sign = "<=" if value <= threshold else ">"
        steps.append(f"{names[feature]} = {value:.2f}  {sign}  {threshold:.2f}")
    return steps


def similar_situations(ctx, over, runs, wickets, runs_last_5, wickets_last_5, venue_avg, k=None) -> pd.DataFrame:
    bundle = ctx["similar"]
    part = bundle["index"][over]
    query = pd.DataFrame([{"runs_so_far": runs, "wickets_lost": wickets, "runs_last_5_overs": runs_last_5,
                           "wickets_last_5_overs": wickets_last_5, "venue_avg_first_innings": venue_avg}])
    k = k or bundle["k"]
    dist, idx = part["nn"].kneighbors(part["scaler"].transform(query[bundle["features"]]), n_neighbors=k)
    return part["ref"].iloc[idx[0]].assign(distance=dist[0].round(2)).reset_index(drop=True)
