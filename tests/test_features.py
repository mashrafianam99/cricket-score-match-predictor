"""Leakage and feature tests. Run from the project root: pytest"""
import numpy as np
import pandas as pd
import pytest

from baselines import runrate_projection
from features import (CATEGORICAL_A, CATEGORICAL_B, NUMERIC_A, NUMERIC_B, add_history_features,
                      build_checkpoints, prior_mean)


def test_prior_mean_uses_only_strictly_earlier_dates():
    dates = ["2020-01-01", "2020-01-05", "2020-01-05", "2020-02-01"]
    out = prior_mean(dates, ["A"] * 4, [100, 200, 300, 400])
    assert np.isnan(out[0])                    # nothing before the first match
    assert out[1] == out[2] == 100             # same-day matches do not see each other
    assert out[3] == pytest.approx(200)        # mean of 100, 200, 300


def test_prior_mean_ignores_other_keys_and_window():
    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
    out = prior_mean(dates, ["A", "B", "A", "A"], [10, 999, 20, 30], window=1)
    assert out[2] == 10 and out[3] == 20       # only A's most recent earlier value


def test_prior_mean_does_not_change_when_future_values_change():
    dates = pd.date_range("2020-01-01", periods=6).astype(str)
    before = prior_mean(dates, ["A"] * 6, [1, 2, 3, 4, 5, 6])
    after = prior_mean(dates, ["A"] * 6, [1, 2, 3, 4, 5, 999])
    pd.testing.assert_series_equal(before, after)


def _toy_matches(n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    teams = ["T1", "T2", "T3"]
    rows = []
    for i in range(n):
        a, b = rng.choice(teams, 2, replace=False)
        rows.append({"match_id": i, "date": f"2020-01-{i + 1:02d}", "season": 2020, "competition": "IPL",
                     "venue": ["V1", "V2"][i % 2], "team1": a, "team2": b, "batting_first": a, "chasing_team": b,
                     "toss_winner": a, "winner": rng.choice([a, b]), "result_type": "normal",
                     "first_innings_total": int(rng.integers(120, 220)), "inn1_complete": True})
    return pd.DataFrame(rows)


def test_history_features_ignore_future_matches():
    """Features of the first 8 matches must be identical whether or not later matches exist."""
    full = add_history_features(_toy_matches(12))
    past_only = add_history_features(_toy_matches(12).iloc[:8])
    cols = ["venue_avg_first_innings", "batting_team_form", "bowling_team_form",
            "batting_first_team_strength", "chasing_team_strength", "head_to_head_win_pct"]
    pd.testing.assert_frame_equal(full.iloc[:8][cols].reset_index(drop=True), past_only[cols])


def test_first_match_has_no_history():
    first = add_history_features(_toy_matches(3)).iloc[0]
    assert np.isnan(first["venue_avg_first_innings"])
    assert first["batting_first_team_strength"] == 0.5


def test_checkpoint_counts_runs_wickets_and_legal_balls():
    rows = []
    for over in range(20):
        for ball in range(6):
            rows.append({"match_id": 1, "innings": 1, "over": over, "runs_total": 1, "is_legal_ball": 1,
                         "is_wicket": int(over == 2 and ball == 0), "wicket_kind": None})
    rows.append({"match_id": 1, "innings": 1, "over": 0, "runs_total": 1, "is_legal_ball": 0,  # a wide
                 "is_wicket": 0, "wicket_kind": None})
    rows.append({"match_id": 1, "innings": 1, "over": 3, "runs_total": 0, "is_legal_ball": 1,
                 "is_wicket": 1, "wicket_kind": "retired hurt"})  # not a dismissal
    rows.append({"match_id": 1, "innings": 2, "over": 0, "runs_total": 6, "is_legal_ball": 1,
                 "is_wicket": 0, "wicket_kind": None})          # second innings must be ignored
    balls = pd.DataFrame(rows)
    matches = pd.DataFrame([{"match_id": 1, "date": "2020-01-01", "season": 2020, "competition": "IPL",
                             "venue": "V", "batting_first": "A", "chasing_team": "B", "winner": "A",
                             "result_type": "normal", "chasing_team_won": 0, "venue_avg_first_innings": 160.0,
                             "batting_team_form": 160.0, "bowling_team_form": 160.0,
                             "first_innings_total": 121, "valid_task_a": True}])
    cp = build_checkpoints(matches, balls, [6, 10, 15], innings_overs=20).set_index("checkpoint_over")
    assert cp.loc[6, "runs_so_far"] == 37         # 36 balls + 1 wide
    assert cp.loc[6, "balls_bowled"] == 37        # 37 legal (36 + the retired-hurt ball)
    assert cp.loc[6, "wickets_lost"] == 1
    assert cp.loc[10, "runs_last_5_overs"] == 30  # overs 5..9
    assert cp.loc[10, "wickets_last_5_overs"] == 0


def test_odi_checkpoint_uses_50_over_innings():
    balls = pd.DataFrame([{"match_id": 1, "innings": 1, "over": o, "runs_total": 1, "is_legal_ball": 1,
                           "is_wicket": 0, "wicket_kind": None} for o in range(50) for _ in range(6)])
    matches = pd.DataFrame([{"match_id": 1, "date": "2020-01-01", "season": 2020, "competition": "ODI",
                             "venue": "V", "batting_first": "A", "chasing_team": "B", "winner": "A",
                             "result_type": "normal", "chasing_team_won": 0, "venue_avg_first_innings": 250.0,
                             "batting_team_form": 250.0, "bowling_team_form": 250.0,
                             "first_innings_total": 300, "valid_task_a": True}])
    cp = build_checkpoints(matches, balls, [10, 20, 30, 40], innings_overs=50).set_index("checkpoint_over")
    assert list(cp.index) == [10, 20, 30, 40]
    assert cp.loc[40, "runs_so_far"] == 240
    assert cp.loc[40, "balls_remaining"] == 60
    assert cp.loc[40, "runrate_projection"] == pytest.approx(300)  # 6 per over for 50 overs


def test_runrate_projection():
    assert runrate_projection(60, 10.0, 84) == pytest.approx(200)


def test_no_outcome_columns_used_as_inputs():
    forbidden = {"final_score_inn1", "first_innings_total", "second_innings_total", "winner",
                 "win_margin_runs", "win_margin_wickets", "chasing_team_won", "match_id"}
    assert not forbidden & set(NUMERIC_A + CATEGORICAL_A)
    assert not forbidden & set(NUMERIC_B + CATEGORICAL_B)
