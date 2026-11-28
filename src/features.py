"""Steps 5-6: checkpoint rows (Task A), innings-break rows (Task B), leakage-safe history, preprocessing.

Leakage rule: every venue / team / head-to-head statistic for a match is computed ONLY from matches
played on an earlier date (strictly before). See prior_mean() and tests/test_features.py.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baselines import runrate_projection
from config import FORM_WINDOW, FORMATS, NOT_DISMISSALS, PROCESSED_DIR

# Task A inputs: only what is known at the checkpoint, nothing from later in the innings.
NUMERIC_A = ["runs_so_far", "wickets_lost", "balls_bowled", "balls_remaining", "current_run_rate",
             "runrate_projection", "runs_last_5_overs", "wickets_last_5_overs",
             "venue_avg_first_innings", "batting_team_form", "bowling_team_form", "season"]
CATEGORICAL_A = ["competition"]
TARGET_A = "final_score_inn1"

# Task B inputs: the complete first innings plus pre-match history; nothing from the second innings.
NUMERIC_B = ["target", "first_innings_wickets_lost", "first_innings_run_rate", "venue_avg_first_innings",
             "batting_first_team_strength", "chasing_team_strength", "head_to_head_win_pct",
             "toss_winner_is_chasing_team", "season"]
CATEGORICAL_B = ["competition", "toss_decision"]
TARGET_B = "chasing_team_won"

# Task C: what makes two match situations "similar".
SIMILARITY_FEATURES = ["runs_so_far", "wickets_lost", "runs_last_5_overs", "wickets_last_5_overs",
                       "venue_avg_first_innings"]


# ---------- leakage-safe history statistics ----------

def prior_mean(dates, keys, values, window: int | None = None) -> pd.Series:
    """For each row: mean of `values` over rows with the same key and a STRICTLY earlier date.

    window=N keeps only the N most recent earlier values ("last N matches").
    Matches on the same day never see each other. NaN values (e.g. no result) are skipped.
    """
    frame = pd.DataFrame({"date": pd.to_datetime(dates), "key": keys,
                          "value": pd.to_numeric(values, errors="coerce")})
    out = pd.Series(np.nan, index=frame.index)
    for _, group in frame.sort_values("date", kind="stable").groupby("key", sort=False):
        group_dates = group["date"].to_numpy()
        group_values = group["value"].to_numpy(dtype=float)
        for idx, day in zip(group.index, group_dates):
            past = group_values[(group_dates < day) & ~np.isnan(group_values)]
            if window:
                past = past[-window:]
            if len(past):
                out.at[idx] = past.mean()
    return out


def latest_mean(dates, keys, values, window: int | None = None) -> dict:
    """Same statistic "as of today" (all matches so far), used by the app for new predictions."""
    frame = pd.DataFrame({"date": pd.to_datetime(dates), "key": keys,
                          "value": pd.to_numeric(values, errors="coerce")}).sort_values("date", kind="stable")
    out = {}
    for key, group in frame.groupby("key"):
        vals = group["value"].dropna().to_numpy()
        if window:
            vals = vals[-window:]
        if len(vals):
            out[key] = float(vals.mean())
    return out


def results_long(m: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match, one per team: value = 1 win, 0 loss, NaN no result."""
    def side(team_col, opp_col):
        won = (m["winner"] == m[team_col]).astype(float).where(m["result_type"] != "no result")
        return pd.DataFrame({"match_id": m["match_id"], "date": m["date"], "team": m[team_col],
                             "opponent": m[opp_col], "value": won})
    return pd.concat([side("team1", "team2"), side("team2", "team1")], ignore_index=True)


def history_sources(m: pd.DataFrame) -> dict:
    """(dates, keys, values, window) for each history statistic. Shared by training and the app."""
    inn1 = m["first_innings_total"].where(m["inn1_complete"])  # only completed 20-over innings count
    res = results_long(m)
    return {
        "venue": (m["date"], m["venue"], inn1, None),
        "competition": (m["date"], m["competition"], inn1, None),
        "batting_form": (m["date"], m["batting_first"], inn1, FORM_WINDOW),  # runs scored batting first
        "bowling_form": (m["date"], m["chasing_team"], inn1, FORM_WINDOW),  # runs conceded bowling first
        "strength": (res["date"], res["team"], res["value"], FORM_WINDOW),  # win rate, last 10
        "head_to_head": (res["date"], res["team"] + " vs " + res["opponent"], res["value"], None),
    }


def add_history_features(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.reset_index(drop=True)
    src = history_sources(m)
    stat = {name: prior_mean(*args) for name, args in src.items()}
    competition_avg = stat["competition"]
    m = m.assign(
        # A venue / team with no history yet falls back to the competition's earlier average.
        venue_avg_first_innings=stat["venue"].fillna(competition_avg),
        batting_team_form=stat["batting_form"].fillna(competition_avg),
        bowling_team_form=stat["bowling_form"].fillna(competition_avg),
    )
    res = results_long(m).assign(strength=stat["strength"].fillna(0.5), h2h=stat["head_to_head"].fillna(0.5))
    batting = res.rename(columns={"team": "batting_first", "strength": "batting_first_team_strength"})
    chasing = res.rename(columns={"team": "chasing_team", "strength": "chasing_team_strength",
                                  "h2h": "head_to_head_win_pct"})  # chasing team's record vs this opponent
    m = m.merge(batting[["match_id", "batting_first", "batting_first_team_strength"]],
                on=["match_id", "batting_first"], how="left")
    m = m.merge(chasing[["match_id", "chasing_team", "chasing_team_strength", "head_to_head_win_pct"]],
                on=["match_id", "chasing_team"], how="left")
    return m


# ---------- Task A: checkpoint rows ----------

def build_checkpoints(matches: pd.DataFrame, balls: pd.DataFrame, checkpoints: list[int],
                      innings_overs: int) -> pd.DataFrame:
    """One row per match per checkpoint over. innings_overs = full innings length (20 or 50)."""
    valid = matches[matches["valid_task_a"]]
    inn1 = balls[(balls["innings"] == 1) & balls["match_id"].isin(valid["match_id"])]
    dismissal = inn1["is_wicket"].astype(bool) & ~inn1["wicket_kind"].isin(NOT_DISMISSALS)
    per_over = (inn1.assign(dismissal=dismissal.astype(int))
                .groupby(["match_id", "over"])
                .agg(runs=("runs_total", "sum"), wkts=("dismissal", "sum"), legal=("is_legal_ball", "sum"))
                .reset_index())

    parts = []
    for c in checkpoints:  # "over" is 0-based, so overs 0..c-1 are the first c overs
        upto = per_over[per_over["over"] < c].groupby("match_id")[["runs", "wkts", "legal"]].sum()
        last5 = per_over[(per_over["over"] >= c - 5) & (per_over["over"] < c)].groupby("match_id")[["runs", "wkts"]].sum()
        last5 = last5.reindex(upto.index, fill_value=0)
        parts.append(pd.DataFrame({
            "match_id": upto.index, "checkpoint_over": c,
            "runs_so_far": upto["runs"].to_numpy(), "wickets_lost": upto["wkts"].to_numpy(),
            "balls_bowled": upto["legal"].to_numpy(),
            "runs_last_5_overs": last5["runs"].to_numpy(), "wickets_last_5_overs": last5["wkts"].to_numpy(),
        }))
    cp = pd.concat(parts, ignore_index=True)
    # An innings already all out before the checkpoint has no "situation" left to predict from.
    cp = cp[cp["wickets_lost"] < 10]
    cp = cp.assign(
        balls_remaining=innings_overs * 6 - cp["balls_bowled"],
        current_run_rate=cp["runs_so_far"] / cp["balls_bowled"] * 6,
    )
    cp = cp.assign(runrate_projection=runrate_projection(cp["runs_so_far"], cp["current_run_rate"],
                                                         cp["balls_remaining"]))
    info = valid[["match_id", "date", "season", "competition", "venue", "batting_first", "chasing_team",
                  "winner", "result_type", "chasing_team_won", "venue_avg_first_innings",
                  "batting_team_form", "bowling_team_form", "first_innings_total"]]
    info = info.rename(columns={"batting_first": "batting_team", "chasing_team": "bowling_team",
                                "first_innings_total": TARGET_A})
    return cp.merge(info, on="match_id").sort_values(["date", "match_id", "checkpoint_over"]).reset_index(drop=True)


# ---------- Task B: one row per match at the innings break ----------

def build_innings_break(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches[matches["valid_task_b"]]
    return pd.DataFrame({
        "match_id": m["match_id"], "date": m["date"], "season": m["season"],
        "competition": m["competition"], "venue": m["venue"],
        "batting_first": m["batting_first"], "chasing_team": m["chasing_team"],
        "target": m["first_innings_total"] + 1,
        "first_innings_wickets_lost": m["inn1_wickets"],
        "first_innings_run_rate": m["first_innings_total"] / m["inn1_legal_balls"] * 6,
        "venue_avg_first_innings": m["venue_avg_first_innings"],
        "batting_first_team_strength": m["batting_first_team_strength"],
        "chasing_team_strength": m["chasing_team_strength"],
        "head_to_head_win_pct": m["head_to_head_win_pct"],
        "toss_winner_is_chasing_team": (m["toss_winner"] == m["chasing_team"]).astype(int),
        "toss_decision": m["toss_decision"],
        TARGET_B: m["chasing_team_won"],
    }).sort_values(["date", "match_id"]).reset_index(drop=True)


# ---------- Step 6: preprocessing ----------

def make_preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    """Imputer (+ scaler) for numbers, one-hot for categories. Fitted inside each Pipeline, so on
    training data only. Trees get unscaled numbers, so their split thresholds read in real units (runs)."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))  # essential for KNN: distances in comparable units
    return ColumnTransformer(
        [("num", Pipeline(numeric_steps), numeric),
         ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        verbose_feature_names_out=False,
    )


def main() -> None:
    all_matches = pd.read_csv(PROCESSED_DIR / "matches_clean.csv")
    balls = pd.read_csv(PROCESSED_DIR / "balls.csv")
    for fmt, spec in FORMATS.items():
        # History is computed within one format: a team's ODI form says little about its T20 form.
        matches = add_history_features(all_matches[all_matches["format"] == fmt])
        checkpoints = build_checkpoints(matches, balls, spec["checkpoints"], spec["overs"])
        innings_break = build_innings_break(matches)
        checkpoints.to_csv(PROCESSED_DIR / f"checkpoints_{fmt}.csv", index=False)
        innings_break.to_csv(PROCESSED_DIR / f"innings_break_{fmt}.csv", index=False)
        print(f"[{fmt}] checkpoints: {len(checkpoints)} rows from {checkpoints['match_id'].nunique()} matches "
              f"{checkpoints.groupby('checkpoint_over').size().to_dict()}; innings break: {len(innings_break)} "
              f"matches, chasing team won {innings_break[TARGET_B].mean():.1%}")


if __name__ == "__main__":
    main()
