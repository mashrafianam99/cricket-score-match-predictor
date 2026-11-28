"""Parse Cricsheet JSON files in data/raw/<competition>/ into matches.csv and balls.csv.

Structure (checked against real files, data_version 1.3.0):
  info     -> teams, dates, season, venue, city, toss, outcome, gender, match_type, overs
  innings  -> list of {team, overs: [{over, deliveries: [...]}], target?, super_over?}
  delivery -> {batter, bowler, runs: {batter, extras, total}, extras?: {wides|noballs|...},
               wickets?: [{player_out, kind, ...}]}
"""
import json
from collections import Counter

import pandas as pd

from config import COMPETITION_FORMAT, CRICSHEET_ZIPS, PROCESSED_DIR, RAW_DIR

ILLEGAL_EXTRAS = ("wides", "noballs")  # these deliveries do not count as one of the 6 balls


def parse_match(match_id: str, competition: str, data: dict) -> tuple[dict, list[dict]]:
    info = data["info"]
    outcome = info["outcome"]
    team1, team2 = info["teams"]
    regular = [inn for inn in data["innings"] if not inn.get("super_over")]
    batting_first = regular[0]["team"] if regular else None
    chasing = (team2 if batting_first == team1 else team1) if batting_first else None

    if outcome.get("result") == "no result":
        result_type, winner = "no result", None
    elif outcome.get("result") == "tie":
        # Ties in this data are decided by a super over; Cricsheet stores that winner as "eliminator".
        result_type, winner = "tie", outcome.get("eliminator")
    else:
        result_type, winner = "normal", outcome.get("winner")

    balls = []
    totals = {}
    target = {}
    for inn_no, inn in enumerate(regular[:2], start=1):
        totals[inn_no] = 0
        if "target" in inn:
            target = inn["target"]
        bowling = team2 if inn["team"] == team1 else team1
        for over in inn["overs"]:
            for ball_no, d in enumerate(over["deliveries"], start=1):
                extras = d.get("extras", {})
                wickets = d.get("wickets", [])
                totals[inn_no] += d["runs"]["total"]
                balls.append({
                    "match_id": match_id,
                    "innings": inn_no,
                    "over": over["over"],  # 0-based: over 0 is the first over
                    "ball": ball_no,
                    "batting_team": inn["team"],
                    "bowling_team": bowling,
                    "batter": d["batter"],
                    "bowler": d["bowler"],
                    "runs_batter": d["runs"]["batter"],
                    "runs_extras": d["runs"]["extras"],
                    "runs_total": d["runs"]["total"],
                    "is_legal_ball": int(not any(k in extras for k in ILLEGAL_EXTRAS)),
                    "is_wicket": int(bool(wickets)),
                    "wicket_kind": wickets[0]["kind"] if wickets else None,
                })

    match = {
        "match_id": match_id,
        "date": info["dates"][0],
        "season": int(info["dates"][0][:4]),  # raw season mixes "2007/08" and 2009; use the year played
        "season_raw": str(info["season"]),
        "competition": competition,
        "venue": info.get("venue"),
        "city": info.get("city"),
        "team1": team1,
        "team2": team2,
        "toss_winner": info["toss"]["winner"],
        "toss_decision": info["toss"]["decision"],
        "batting_first": batting_first,
        "chasing_team": chasing,
        "winner": winner,
        "result_type": result_type,
        "method": outcome.get("method"),  # e.g. "D/L" for rain-affected results
        "win_margin_runs": outcome.get("by", {}).get("runs"),
        "win_margin_wickets": outcome.get("by", {}).get("wickets"),
        "first_innings_total": totals.get(1),
        "second_innings_total": totals.get(2),
        "target_runs": target.get("runs"),
        "target_overs": target.get("overs"),  # below 20 means the chase was shortened
        "scheduled_overs": info.get("overs"),
        "gender": info.get("gender"),
        "match_type": info.get("match_type"),
    }
    return match, balls


def main() -> None:
    matches, balls, skipped = [], [], Counter()
    for competition in CRICSHEET_ZIPS:
        fmt = COMPETITION_FORMAT[competition]  # Cricsheet match_type is "T20" or "ODI", same as our names
        for path in sorted((RAW_DIR / competition).glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            info = data["info"]
            if info.get("gender") != "male" or info.get("match_type") != fmt:
                skipped[f"not men's {fmt}"] += 1
                continue
            if not data.get("innings"):
                skipped["no innings played"] += 1
                continue
            match, match_balls = parse_match(path.stem, competition, data)
            matches.append({**match, "format": fmt})
            balls.extend(match_balls)

    matches_df = pd.DataFrame(matches).sort_values(["date", "match_id"])
    balls_df = pd.DataFrame(balls)
    check(matches_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matches_df.to_csv(PROCESSED_DIR / "matches.csv", index=False)
    balls_df.to_csv(PROCESSED_DIR / "balls.csv", index=False)

    print(f"Parsed {len(matches_df)} matches, {len(balls_df)} deliveries")
    print(matches_df.groupby(["format", "competition"]).size().to_string())
    print(f"Skipped {sum(skipped.values())} files: {dict(skipped) or 'none'}")
    print("Result types:", matches_df["result_type"].value_counts().to_dict())
    print("Rain-affected (D/L method):", int(matches_df["method"].notna().sum()))
    print("Chase shortened (target overs < scheduled):",
          int((matches_df["target_overs"] < matches_df["scheduled_overs"]).sum()))


def check(matches_df: pd.DataFrame) -> None:
    """Self-check against Cricsheet's own numbers: in a full-length chase, target = 1st-innings runs + 1."""
    full = matches_df[(matches_df["target_overs"] == matches_df["scheduled_overs"]) & matches_df["target_runs"].notna()]
    bad = full[full["target_runs"] != full["first_innings_total"] + 1]
    print(f"Check: {len(full) - len(bad)}/{len(full)} full chases have target == first innings + 1")
    if len(bad):
        print(bad[["match_id", "first_innings_total", "target_runs"]].to_string(index=False))


if __name__ == "__main__":
    main()
