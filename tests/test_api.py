"""API tests for the Vercel version (index.py). Needs the trained models, like test_app.py."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "ODI" / "similar_situations.joblib").exists(),
                                reason="run the pipeline first to create models/")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    import index
    return TestClient(index.app)


def situation(client, fmt):
    meta = client.get("/api/meta", params={"fmt": fmt}).json()
    comp = next(iter(meta["competitions"]))
    teams = meta["competitions"][comp]["teams"]
    return meta, {"fmt": fmt, "competition": comp, "venue": meta["competitions"][comp]["venues"][0],
                  "batting": teams[0], "bowling": teams[1], "over": meta["checkpoints"][1],
                  "runs": 90, "wickets": 2, "runs_last_5": 40, "wickets_last_5": 1}


@pytest.mark.parametrize("fmt", ["T20", "ODI"])
def test_score_similar_and_win_answer_for_each_format(client, fmt):
    meta, s = situation(client, fmt)
    score = client.get("/api/score", params=s)
    assert score.status_code == 200
    preds = score.json()["predictions"]
    assert len(preds) == 4 and preds[-1]["model"].endswith("(baseline)")
    assert all(p["predicted"] > s["runs"] for p in preds)

    sim = client.get("/api/similar", params={**s, "k": 5}).json()
    assert len(sim["rows"]) == 5 and sim["stats"]["min"] <= sim["stats"]["mean"] <= sim["stats"]["max"]

    win = client.get("/api/win", params={"fmt": fmt, "competition": s["competition"], "venue": s["venue"],
                                         "batting_first": s["batting"], "chasing": s["bowling"], "score": 200,
                                         "wickets": 6, "overs": meta["overs"], "toss_winner": s["bowling"]}).json()
    assert set(win["probs"]) == {"Logistic Regression", "KNN", "Decision Tree"}
    assert all(0 <= p <= 1 for p in win["probs"].values())
    assert win["steps"][-1].startswith("Leaf")


def test_invalid_inputs_are_rejected_with_422(client):
    _, s = situation(client, "T20")
    assert client.get("/api/score", params={**s, "competition": "Nope"}).status_code == 422
    assert client.get("/api/score", params={**s, "over": 7}).status_code == 422
    assert client.get("/api/score", params={**s, "runs_last_5": 500}).status_code == 422
    assert client.get("/api/meta", params={"fmt": "Test"}).status_code == 422
    bad_overs = client.get("/api/win", params={"fmt": "T20", "competition": "IPL", "venue": "x", "batting_first": "a",
                                               "chasing": "b", "score": 150, "wickets": 10, "overs": 18.7})
    assert bad_overs.status_code == 422 and "not a valid overs value" in bad_overs.json()["detail"]


def test_analysis_lists_figures_that_the_figure_route_serves(client):
    a = client.get("/api/analysis", params={"fmt": "ODI"}).json()
    assert a["figures"] and a["tree_rules"]
    img = client.get(f"/api/figure/ODI/{a['figures'][0]}")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get("/api/figure/ODI/..%2F..%2Findex.py").status_code == 404
