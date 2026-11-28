"""Step 3: normalize names, flag exclusions, write matches_clean.csv.

Decisions (documented for the report):
- No-result matches: excluded from Task B (no winner). Kept for Task A if the first innings finished.
- Ties (decided by super over): excluded from Task B, since the chase ended exactly level.
- Rain-affected (D/L method) or shortened chases (target overs < 20): excluded from Task B.
- Task A needs a complete 20-over first innings: 120 legal balls bowled or all out.
  A reduced-overs first innings breaks the 20-over assumption, so it is excluded.
"""
import pandas as pd

from config import FORMATS, NOT_DISMISSALS, PROCESSED_DIR, TEAM_NAME_MAP, VENUE_NAME_MAP

TEAM_COLUMNS = ["team1", "team2", "toss_winner", "batting_first", "chasing_team", "winner"]


def first_innings_summary(balls: pd.DataFrame) -> pd.DataFrame:
    inn1 = balls[balls["innings"] == 1]
    dismissal = inn1["is_wicket"].astype(bool) & ~inn1["wicket_kind"].isin(NOT_DISMISSALS)
    return (inn1.assign(dismissal=dismissal.astype(int))
            .groupby("match_id")
            .agg(inn1_legal_balls=("is_legal_ball", "sum"), inn1_wickets=("dismissal", "sum")))


def clean(matches: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    m = matches.copy()
    m[TEAM_COLUMNS] = m[TEAM_COLUMNS].replace(TEAM_NAME_MAP)
    m["venue"] = m["venue"].replace(VENUE_NAME_MAP)
    m = m.merge(first_innings_summary(balls), on="match_id", how="left")
    full_overs = m["format"].map({name: fmt["overs"] for name, fmt in FORMATS.items()})  # 20 or 50
    m["inn1_complete"] = (m["inn1_legal_balls"] >= full_overs * 6) | (m["inn1_wickets"] >= 10)
    m["valid_task_a"] = m["inn1_complete"] & (m["scheduled_overs"] == full_overs)
    m["valid_task_b"] = (m["valid_task_a"] & (m["result_type"] == "normal")
                         & m["method"].isna() & (m["target_overs"] == full_overs))
    m["chasing_team_won"] = (m["winner"] == m["chasing_team"]).astype(int)
    return m


def print_summary(m: pd.DataFrame) -> None:
    reasons = {
        "no result": m["result_type"] == "no result",
        "tie": m["result_type"] == "tie",
        "rain-affected (D/L)": m["method"].notna(),
        "chase shortened": m["target_overs"] < m["scheduled_overs"],
        "first innings not complete": ~m["inn1_complete"],
    }
    print("Matches flagged per reason (a match can have several reasons):")
    print(pd.DataFrame({r: mask.groupby(m["competition"]).sum() for r, mask in reasons.items()}).T.to_string())
    usable = m.groupby("competition")[["valid_task_a", "valid_task_b"]].sum()
    print("\nUsable matches (Task A score / Task B outcome):")
    print(usable.assign(total=m.groupby("competition").size()).to_string())
    print("\nTask B matches per season and competition:")
    print(m[m["valid_task_b"]].groupby(["season", "competition"]).size().unstack(fill_value=0).to_string())


def main() -> None:
    matches = pd.read_csv(PROCESSED_DIR / "matches.csv")
    balls = pd.read_csv(PROCESSED_DIR / "balls.csv")
    m = clean(matches, balls)
    m.to_csv(PROCESSED_DIR / "matches_clean.csv", index=False)
    print_summary(m)


if __name__ == "__main__":
    main()
