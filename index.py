"""JSON API for the web version (Vercel). The page itself is public/index.html; this serves /api/*.

Run locally:  uvicorn index:app --reload   (then open http://127.0.0.1:8000)
Same models and helpers as the Streamlit app (src/predict.py); every input is validated here.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import predict  # noqa: E402
from config import FIGURES_DIR  # noqa: E402

Fmt = Literal["T20", "ODI"]
SCORE_MAX = {"T20": 300, "ODI": 500}
CACHE = {"Cache-Control": "public, max-age=3600"}  # answers only change when the models are retrained

app = FastAPI(title="Cricket Score & Outcome Predictor API", docs_url="/api/docs", openapi_url="/api/openapi.json")


@lru_cache(maxsize=2)
def context(fmt: str) -> dict:
    return predict.load_all(fmt)


def records(df) -> list[dict]:
    """DataFrame -> JSON-safe rows (numpy types and NaN become plain JSON)."""
    return json.loads(df.to_json(orient="records"))


def check_competition(ctx: dict, competition: str) -> None:
    if competition not in ctx["competitions"]:
        raise HTTPException(422, f"Unknown competition {competition!r} for {ctx['format']}")


@app.get("/api/meta")
def meta(fmt: Fmt = "T20"):
    """Everything the form needs: competitions with their venues and recent teams, checkpoints, k."""
    ctx = context(fmt)
    m = ctx["matches"]
    return {
        "format": fmt, "overs": ctx["overs"], "checkpoints": ctx["checkpoints"], "season": ctx["season"],
        "matches": len(m), "score_max": SCORE_MAX[fmt], "similar_k": int(ctx["similar"]["k"]),
        "competitions": {c: {"venues": predict.venues(m, c), "teams": predict.recent_teams(m, c)}
                         for c in ctx["competitions"]},
    }


def situation(fmt, competition, venue, batting, bowling, over, runs, wickets, runs_last_5, wickets_last_5):
    """Shared validation + feature row for the score and similar-situations endpoints."""
    ctx = context(fmt)
    check_competition(ctx, competition)
    if over not in ctx["checkpoints"]:
        raise HTTPException(422, f"over must be one of {ctx['checkpoints']}")
    if runs > SCORE_MAX[fmt] or runs_last_5 > runs or wickets_last_5 > wickets:
        raise HTTPException(422, "Need runs <= score max, last-5 runs <= runs and last-5 wickets <= wickets")
    X = predict.score_features(ctx, competition, venue, batting, bowling, over, runs, wickets,
                               runs_last_5, wickets_last_5)
    return ctx, X


@app.get("/api/score")
def score(fmt: Fmt, competition: str, venue: str, batting: str, bowling: str, over: int,
          runs: int = Query(ge=0), wickets: int = Query(ge=0, le=9),
          runs_last_5: int = Query(ge=0), wickets_last_5: int = Query(ge=0)):
    ctx, X = situation(fmt, competition, venue, batting, bowling, over, runs, wickets, runs_last_5, wickets_last_5)
    return {
        "predictions": records(predict.predict_score(ctx, X)),
        "context": {"venue_avg": float(X["venue_avg_first_innings"].iloc[0]),
                    "batting_form": float(X["batting_team_form"].iloc[0]),
                    "bowling_form": float(X["bowling_team_form"].iloc[0])},
    }


@app.get("/api/similar")
def similar(fmt: Fmt, competition: str, venue: str, batting: str, bowling: str, over: int,
            runs: int = Query(ge=0), wickets: int = Query(ge=0, le=9),
            runs_last_5: int = Query(ge=0), wickets_last_5: int = Query(ge=0), k: int = Query(15, ge=3, le=30)):
    ctx, X = situation(fmt, competition, venue, batting, bowling, over, runs, wickets, runs_last_5, wickets_last_5)
    venue_avg = float(X["venue_avg_first_innings"].iloc[0])
    sim = predict.similar_situations(ctx, over, runs, wickets, runs_last_5, wickets_last_5, venue_avg, k)
    decided = sim[sim["result_type"] == "normal"]
    cols = ["final_score_inn1", "winner", "runs_so_far", "wickets_lost", "batting_team", "bowling_team", "venue",
            "date", "competition", "runs_last_5_overs", "distance"]
    return {
        "venue_avg": venue_avg,
        "rows": records(sim[cols]),
        "stats": {"mean": float(sim["final_score_inn1"].mean()), "min": int(sim["final_score_inn1"].min()),
                  "max": int(sim["final_score_inn1"].max()),
                  "bat_first_won": float(1 - decided["chasing_team_won"].mean()) if len(decided) else None},
    }


@app.get("/api/win")
def win(fmt: Fmt, competition: str, venue: str, batting_first: str, chasing: str,
        score: int = Query(ge=0), wickets: int = Query(ge=0, le=10), overs: float = Query(gt=0),
        toss_winner: str = "", toss_decision: Literal["bat", "field"] = "field"):
    ctx = context(fmt)
    check_competition(ctx, competition)
    if overs > ctx["overs"] or score > SCORE_MAX[fmt] + 20:
        raise HTTPException(422, f"overs must be <= {ctx['overs']} and score <= {SCORE_MAX[fmt] + 20}")
    try:
        X = predict.win_features(ctx, competition, venue, batting_first, chasing, score, wickets, overs,
                                 toss_winner, toss_decision)
    except ValueError as exc:  # e.g. 18.7 overs
        raise HTTPException(422, f"{exc}. Example: 18.3 means 18 overs and 3 balls.") from None
    return {"probs": predict.predict_win(ctx, X), "steps": predict.tree_decision_path(ctx, X)}


@app.get("/api/analysis")
def analysis(fmt: Fmt):
    """Test-season metrics for both tasks, the list of saved figures and the tree rules."""
    ctx = context(fmt)
    res = ctx["results"]
    a = res[(res.task == "A") & (res.split == "test")]
    b = res[(res.task == "B") & (res.split == "test")].sort_values("roc_auc", ascending=False)
    rules = ROOT / "reports" / f"tree_rules_{fmt}.txt"
    return {
        "checkpoints": [str(c) for c in ctx["checkpoints"]] + ["all"],
        "mae": records(a[["model", "checkpoint", "mae"]]),
        "classification": records(b[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]]),
        "figures": sorted(p.name for p in (FIGURES_DIR / fmt).glob("*.png")),
        "tree_rules": rules.read_text(encoding="utf-8") if rules.exists() else None,
    }


@app.get("/api/figure/{fmt}/{name}")
def figure(fmt: Fmt, name: str):
    # Only names that exist in the folder listing are served, so no path can escape it.
    allowed = {p.name: p for p in (FIGURES_DIR / fmt).glob("*.png")}
    if name not in allowed:
        raise HTTPException(404, "No such figure")
    return FileResponse(allowed[name], media_type="image/png", headers=CACHE)


# Local runs: serve the page too. On Vercel, public/ is served by the CDN before requests reach this app.
if (ROOT / "public").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")
