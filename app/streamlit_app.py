"""Streamlit app. Run from the project root: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent / "src"))
sys.path.insert(0, str(APP_DIR))

import ui  # noqa: E402
from config import FIGURES_DIR, FORMATS, ROOT  # noqa: E402
from predict import (load_all, predict_score, predict_win, score_features, similar_situations,  # noqa: E402
                     tree_decision_path, win_features)

st.set_page_config(page_title="Cricket Score & Outcome Predictor", page_icon="🏏", layout="wide")

# Distance in standardized units; normal inputs have nearest neighbours around 0.2-0.4.
FAR_NEIGHBOUR_DISTANCE = 1.0

# Starting values for the inputs, typical for each format.
DEFAULTS = {
    "T20": {"runs": 85, "wickets": 2, "runs_last_5": 45, "score_max": 300, "inn_score": 175, "inn_wickets": 6},
    "ODI": {"runs": 110, "wickets": 2, "runs_last_5": 30, "score_max": 500, "inn_score": 280, "inn_wickets": 7},
}
FIGURE_GROUPS = {"eda_": "Exploratory data analysis", "taskA_": "Task A · score regression",
                 "taskB_": "Task B · match outcome", "taskC_": "Task C · similar situations"}


@st.cache_resource
def context(fmt: str):
    return load_all(fmt)


ui.inject_css()
fmt = st.session_state.get("format") or "T20"  # the switch below sets this; read it first for the header
try:
    ctx = context(fmt)
except FileNotFoundError as exc:
    st.error(f"Missing data or model file: {exc.filename}. Run the pipeline first (see README).")
    st.stop()

matches = ctx["matches"]
full_overs = ctx["overs"]
defaults = DEFAULTS[fmt]
competitions = list(ctx["competitions"])

def keep_a_format_selected() -> None:
    """Clicking the active segment would deselect it; put the previous format back instead."""
    if st.session_state.format is None:
        st.session_state.format = st.session_state.get("last_format", "T20")
    st.session_state.last_format = st.session_state.format


ui.hero(fmt, len(matches), competitions, full_overs)
st.segmented_control("Format", list(FORMATS), default="T20", key="format", on_change=keep_a_format_selected,
                     format_func=lambda f: f"{f} · {', '.join(FORMATS[f]['competitions'])}"
                     if list(FORMATS[f]["competitions"]) != [f] else f)


def key(name: str) -> str:
    """Widget keys are per format, so switching format never carries a T20 team/venue into ODI."""
    return f"{fmt}_{name}"


def recent_teams(competition: str) -> list[str]:
    """Teams that played in the competition's last two seasons (current names)."""
    m = matches[matches["competition"] == competition]
    recent = m[m["season"] >= sorted(m["season"].unique())[-2]]
    return sorted(set(recent["team1"]) | set(recent["team2"]))


def venues(competition: str) -> list[str]:
    return list(matches[matches["competition"] == competition]["venue"].value_counts().index)


def chart_caption(path: Path) -> str:
    """eda_3_run_rate_by_over.png -> "run rate by over"; taskA_mae_by_checkpoint.png -> "mae by checkpoint"."""
    words = path.stem.split("_")[1:]
    return " ".join(words[1:] if words and words[0].isdigit() else words)


tab_score, tab_win, tab_similar, tab_analysis = st.tabs(
    [":material/scoreboard: Score", ":material/emoji_events: Win chance", ":material/group_work: Similar",
     ":material/insights: Analysis"])

# Inputs sit in rows (not tall columns): on a phone Streamlit stacks columns, so rows keep reading order.
with tab_score:
    inputs, result = st.columns([11, 12], gap="large")
    with inputs, st.container(border=True):
        ui.eyebrow("Match")
        c1, c2 = st.columns([2, 3])
        competition = c1.selectbox("Competition", competitions, key=key("a_comp"))
        venue = c2.selectbox("Venue", venues(competition), key=key("a_venue"))
        teams = recent_teams(competition)
        c1, c2 = st.columns(2)
        batting = c1.selectbox("Batting team", teams, key=key("a_bat"))
        bowling = c2.selectbox("Bowling team", [t for t in teams if t != batting], key=key("a_bowl"))
        ui.eyebrow("Situation")
        c1, c2, c3 = st.columns(3)
        over = c1.selectbox("After over", ctx["checkpoints"], index=1, key=key("a_over"))
        runs = c2.number_input("Score", 0, defaults["score_max"], defaults["runs"], key=key("a_runs"))
        wickets = c3.number_input("Wickets", 0, 9, defaults["wickets"], key=key("a_wkts"))
        c1, c2 = st.columns(2)
        runs_last_5 = c1.number_input("Runs, last 5 overs", 0, int(runs), min(int(runs), defaults["runs_last_5"]))
        wickets_last_5 = c2.number_input("Wickets, last 5 overs", 0, int(wickets), min(int(wickets), 1))

    X = score_features(ctx, competition, venue, batting, bowling, over, runs, wickets, runs_last_5, wickets_last_5)
    with result:
        ui.score_board(predict_score(ctx, X), runs, wickets, over, full_overs)
        st.caption(f"Context used: venue average {X['venue_avg_first_innings'][0]:.0f} · {batting} recent "
                   f"batting-first average {X['batting_team_form'][0]:.0f} · {bowling} recent runs conceded "
                   f"{X['bowling_team_form'][0]:.0f}. Bands show each model's typical error at this over.")

with tab_win:
    inputs, result = st.columns([11, 12], gap="large")
    with inputs, st.container(border=True):
        ui.eyebrow("Match")
        c1, c2 = st.columns([2, 3])
        competition_b = c1.selectbox("Competition", competitions, key=key("b_comp"))
        venue_b = c2.selectbox("Venue", venues(competition_b), key=key("b_venue"))
        teams_b = recent_teams(competition_b)
        c1, c2 = st.columns(2)
        batting_first = c1.selectbox("Batting first", teams_b, key=key("b_bat"))
        chasing = c2.selectbox("Chasing", [t for t in teams_b if t != batting_first], key=key("b_chase"))
        ui.eyebrow("First innings")
        c1, c2, c3 = st.columns(3)
        score = c1.number_input("Score", 30, defaults["score_max"] + 20, defaults["inn_score"], key=key("b_score"))
        wickets_b = c2.number_input("Wickets", 0, 10, defaults["inn_wickets"], key=key("b_wkts"))
        overs_batted = c3.number_input("Overs", 1.0, float(full_overs), float(full_overs), step=0.1, format="%.1f",
                                       key=key("b_overs"), help=f"Cricket notation: {full_overs - 2}.3 = "
                                       f"{full_overs - 2} overs and 3 balls. Below {full_overs} only if all out.")
        ui.eyebrow("Toss")
        c1, c2 = st.columns(2)
        toss_winner = c1.selectbox("Won by", [batting_first, chasing], key=key("b_toss"))
        toss_decision = c2.selectbox("Chose to", ["field", "bat"], key=key("b_decision"))

    with result:
        if overs_batted < full_overs and wickets_b < 10:
            st.warning(f"An innings shorter than {full_overs} overs should end all out (10 wickets); "
                       "the models were trained on full-length innings only.")
        try:
            Xb = win_features(ctx, competition_b, venue_b, batting_first, chasing, score, wickets_b, overs_batted,
                              toss_winner, toss_decision)
        except ValueError as exc:  # e.g. 18.7 overs; not st.stop(), which would also blank the later tabs
            st.error(f"{exc}. Example: 18.3 means 18 overs and 3 balls.")
            Xb = None
        if Xb is not None:
            ui.win_board(predict_win(ctx, Xb), batting_first, chasing, score, wickets_b, overs_batted)
            ui.decision_steps(tree_decision_path(ctx, Xb))

with tab_similar:
    venue_avg = float(X["venue_avg_first_innings"][0])
    ui.note(f"Past innings most like <b>{runs}/{wickets} after {over} overs</b> ({runs_last_5} runs and "
            f"{wickets_last_5} wicket(s) in the last 5 overs, venue average {venue_avg:.0f}). "
            "Change the situation on the Score tab.")  # all values are numbers, nothing to escape
    k = st.slider("Number of similar innings (k)", 3, 30, int(ctx["similar"]["k"]), key=key("k"))
    sim = similar_situations(ctx, over, runs, wickets, runs_last_5, wickets_last_5, venue_avg, k)
    if sim["distance"].min() > FAR_NEIGHBOUR_DISTANCE:
        st.warning("No past innings was really like this one, so the matches below are only loosely similar "
                   "(see the distance column).")
    decided = sim[sim["result_type"] == "normal"]
    ui.stat_cards([
        (f"{sim['final_score_inn1'].mean():.0f}", "average final score"),
        (f"{sim['final_score_inn1'].min()}–{sim['final_score_inn1'].max()}", "range of final scores"),
        (f"{(1 - decided['chasing_team_won']).mean():.0%}", "won by the team batting first"),
    ])
    table = sim.assign(situation=sim["runs_so_far"].astype(str) + "/" + sim["wickets_lost"].astype(str))
    st.dataframe(
        table[["final_score_inn1", "winner", "situation", "batting_team", "bowling_team", "venue", "date",
               "competition", "runs_last_5_overs", "distance"]],
        hide_index=True, width="stretch",
        column_config={
            "final_score_inn1": st.column_config.NumberColumn("Final", help="Final first-innings score"),
            "winner": "Winner", "situation": st.column_config.TextColumn("Then", help=f"Score after {over} overs"),
            "batting_team": "Batting", "bowling_team": "Bowling", "venue": "Venue", "date": "Date",
            "competition": "Comp.", "runs_last_5_overs": "Last 5 ov",
            "distance": st.column_config.NumberColumn("Distance", format="%.2f",
                                                      help="How different from your situation (0 = identical)"),
        })

with tab_analysis:
    st.subheader(f"{fmt} models on the 2025–26 test seasons")
    st.caption("Each model was tuned on earlier seasons and evaluated once on these matches.")
    res = ctx["results"]
    a = res[(res.task == "A") & (res.split == "test")]
    column_order = [str(c) for c in ctx["checkpoints"]] + ["all"]  # avoid text sort "10, 15, 6"
    mae = a.pivot(index="model", columns="checkpoint", values="mae")[column_order]
    mae.columns = [f"After {c}" if c != "all" else "All" for c in mae.columns]
    ui.eyebrow("Task A · score error (MAE, runs — lower is better)")
    st.dataframe(mae.sort_values("All").reset_index(), hide_index=True, width="stretch",
                 column_config={"model": "Model",
                                **{c: st.column_config.NumberColumn(c, format="%.1f") for c in mae.columns}})
    ui.eyebrow("Task B · chasing-team win (higher is better)")
    b = res[(res.task == "B") & (res.split == "test")].sort_values("roc_auc", ascending=False)
    pct = {c: st.column_config.NumberColumn(c.replace("_", "-").upper() if c == "roc_auc" else c.title(),
                                            format="%.3f") for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
    st.dataframe(b[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]], hide_index=True, width="stretch",
                 column_config={"model": "Model", **pct})

    figures = sorted((FIGURES_DIR / fmt).glob("*.png"))
    for prefix, title in FIGURE_GROUPS.items():
        group = [f for f in figures if f.name.startswith(prefix)]
        with st.expander(f"{title} ({len(group)} chart{'s' if len(group) != 1 else ''})", icon=":material/bar_chart:"):
            for left, right in zip(group[0::2], group[1::2] + [None]):
                c1, c2 = st.columns(2)
                c1.image(str(left), caption=chart_caption(left))
                if right:
                    c2.image(str(right), caption=chart_caption(right))
    rules = ROOT / "reports" / f"tree_rules_{fmt}.txt"
    if rules.exists():
        with st.expander("Decision tree rules (export_text)", icon=":material/account_tree:"):
            st.code(rules.read_text(encoding="utf-8"), language=None)

ui.footer()
