"""Visual layer for the Streamlit app: CSS tokens and small HTML components ("Scoreboard" design).

Colours: pitch green (primary), cricket-whites cream (background), leather red (batting-first side).
All data-derived text goes through html.escape before it is placed in HTML.
"""
from html import escape

import streamlit as st

TOO_CLOSE = 0.53  # below this average win chance for either side, don't name a favourite

CSS = """
<style>
:root {
  --pitch: #1E6B47; --pitch-dark: #0F2E22; --pitch-soft: #E3EFE8;
  --leather: #B4232A; --leather-soft: #F6E3E1;
  --ink: #1C2B25; --muted: #5B6B63; --line: #DCD6C8; --card: #FFFFFF; --cream: #F6F4EE;
  --track: #F0EDE4; --band: rgba(30,107,71,.28); --base-band: #C9C2B2; --base-dot: #8C8A80;
  --shadow: rgba(28,43,37,.05);
  --display: "Barlow Condensed", "Arial Narrow", sans-serif;
}
.block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: transparent; }

/* Hero band: dark pitch with mowing stripes */
.hero { position: relative; overflow: hidden; border-radius: 18px; padding: 26px 30px 24px; margin-bottom: 18px;
  background: linear-gradient(135deg, #0F2E22 0%, #1E6B47 100%); color: #F6F4EE; }
.hero::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  background: repeating-linear-gradient(90deg, rgba(255,255,255,.045) 0 46px, transparent 46px 92px); }
.hero > * { position: relative; z-index: 1; }
.hero-eyebrow { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .8; }
.hero-title { font-family: var(--display); font-weight: 700; text-transform: uppercase; letter-spacing: .02em;
  font-size: clamp(1.9rem, 4.6vw, 3.1rem); line-height: 1.02; margin: 6px 0 8px; color: #fff; }
.hero-sub { max-width: 640px; opacity: .88; font-size: .98rem; line-height: 1.5; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); border-radius: 999px;
  padding: 4px 12px; font-size: .8rem; font-variant-numeric: tabular-nums; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { padding: 10px 14px; font-weight: 600; }

/* Section labels and cards */
.eyebrow { font-size: .72rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 2px; }
.board { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 20px 22px;
  box-shadow: 0 1px 2px var(--shadow), 0 8px 24px var(--shadow); margin: 6px 0 12px; color: var(--ink); }
.big { font-family: var(--display); font-weight: 700; font-size: clamp(3rem, 9vw, 4.6rem); line-height: .95;
  color: var(--pitch); font-variant-numeric: tabular-nums; }
.sub { color: var(--muted); font-size: .92rem; margin-top: 4px; }
.board-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.board-head > div:first-child { flex: 1; min-width: 0; }  /* long eyebrow wraps instead of pushing "Now" down */
.now { flex-shrink: 0; background: var(--pitch-soft); color: var(--pitch-dark); border-radius: 12px; padding: 10px 14px;
  font-variant-numeric: tabular-nums; text-align: right; }
.now b { font-family: var(--display); font-size: 1.7rem; display: block; line-height: 1; }

/* Prediction ranges ("forest plot") */
.forest { margin-top: 18px; display: grid; gap: 10px; }
.pred-row { display: grid; grid-template-columns: minmax(110px, 190px) 1fr 52px; align-items: center; gap: 12px; }
.pr-name { font-size: .9rem; font-weight: 500; }
.pr-track { position: relative; height: 14px; background: var(--track); border-radius: 999px; }
.pr-band { position: absolute; top: 3px; height: 8px; border-radius: 999px; background: var(--band); }
.pr-dot { position: absolute; top: -2px; width: 18px; height: 18px; margin-left: -9px; border-radius: 50%;
  background: var(--pitch); border: 3px solid var(--card); box-shadow: 0 0 0 1px var(--pitch); }
.pred-row.main .pr-name { font-weight: 700; color: var(--pitch); }
.pred-row.baseline .pr-band { background: repeating-linear-gradient(90deg, var(--base-band) 0 6px, transparent 6px 10px); }
.pred-row.baseline .pr-dot { background: var(--base-dot); box-shadow: 0 0 0 1px var(--base-dot); }
.pred-row.baseline .pr-name { color: var(--muted); }
.pr-val { font-family: var(--display); font-weight: 700; font-size: 1.35rem; text-align: right;
  font-variant-numeric: tabular-nums; }
.axis { display: flex; justify-content: space-between; color: var(--muted); font-size: .75rem; margin-top: 6px;
  padding-left: calc(min(190px, 30%) + 12px); padding-right: 64px; font-variant-numeric: tabular-nums; }

/* Win chance */
.versus { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 12px; }
.team .tname { font-family: var(--display); font-weight: 700; font-size: clamp(1.25rem, 3.4vw, 1.7rem);
  line-height: 1.05; text-transform: uppercase; }
.team.bat .tname { color: var(--leather); }
.team.chase { text-align: right; }
.team.chase .tname { color: var(--pitch); }
.target { text-align: center; background: var(--cream); border: 1px solid var(--line); border-radius: 12px;
  padding: 8px 14px; }
.target b { font-family: var(--display); font-size: 2rem; line-height: 1; display: block; font-variant-numeric: tabular-nums; }
.verdict { margin: 18px 0 6px; font-size: 1.05rem; }
.verdict b.c { color: var(--pitch); }
.verdict b.b { color: var(--leather); }
.win-row { margin-top: 12px; }
.win-label { display: flex; justify-content: space-between; font-size: .85rem; margin-bottom: 4px; }
.win-bar { display: flex; height: 30px; border-radius: 8px; overflow: hidden; font-weight: 700; font-size: .85rem;
  font-variant-numeric: tabular-nums; color: #fff; }
.win-bar span { display: flex; align-items: center; padding: 0 10px; white-space: nowrap; min-width: 0; }
.win-bar .b { background: #B4232A; }  /* white text needs the dark shade in both themes */
.win-bar .c { background: #1E6B47; justify-content: flex-end; }

/* Decision path */
.steps { list-style: none; padding: 0; margin: 8px 0 0; display: grid; gap: 6px; counter-reset: step; }
.steps li { counter-increment: step; display: flex; gap: 10px; align-items: baseline; background: var(--cream);
  border-radius: 10px; padding: 8px 12px; font-family: "JetBrains Mono", monospace; font-size: .82rem;
  overflow-wrap: anywhere; }
.steps li::before { content: counter(step); font-family: var(--display); font-weight: 700; color: var(--muted); }
.steps li.leaf { background: var(--pitch-soft); color: var(--pitch-dark); font-family: inherit; font-weight: 600; }

.note { background: var(--pitch-soft); border-left: 4px solid var(--pitch); border-radius: 10px;
  padding: 12px 16px; color: var(--pitch-dark); margin: 4px 0 14px; line-height: 1.5; }

/* Stat cards */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 8px 0 14px; }
.stat { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; }
.stat b { font-family: var(--display); font-size: 2.1rem; line-height: 1; display: block; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.stat span { color: var(--muted); font-size: .8rem; }

.footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--line); color: var(--muted); font-size: .8rem; }
.footer a { color: var(--pitch); }

@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
  .hero { padding: 20px 18px; border-radius: 14px; }
  /* all four tabs must fit: drop icons, tighten padding */
  .stTabs [data-baseweb="tab"] { padding: 8px 8px; }
  .stTabs [data-baseweb="tab"] span[role="img"] { display: none !important; }  /* icon has an inline style */
  .board-head { flex-wrap: wrap; }  /* "Now" box drops below the headline instead of squeezing it */
  .now { text-align: left; }
  .board { padding: 16px; }
  .pred-row { grid-template-columns: 96px 1fr 44px; gap: 8px; }
  .pr-name { font-size: .8rem; }
  .axis { padding-left: 104px; padding-right: 52px; }
  .versus { grid-template-columns: 1fr; text-align: left; }
  .team.chase { text-align: left; }
  .target { justify-self: start; }
}
</style>
"""


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# Same tokens for Streamlit's dark theme; --pitch-dark doubles as "text on a soft green surface".
DARK_CSS = """<style>:root {
  --pitch: #4FBF86; --pitch-dark: #CFEBDC; --pitch-soft: #17352A;
  --leather: #E8676C; --leather-soft: #3A1D1F;
  --ink: #E8EDE9; --muted: #9AAAA2; --line: #2A3832; --card: #141D19; --cream: #1B2722;
  --track: #22302A; --band: rgba(79,191,134,.30); --base-band: #4A564F; --base-dot: #8D9A93;
  --shadow: rgba(0,0,0,.25);
}</style>"""


def inject_css() -> None:
    """Page CSS; the dark token set is added when the viewer's Streamlit theme is dark."""
    html(CSS + (DARK_CSS if st.context.theme.type == "dark" else ""))


def hero(fmt: str, n_matches: int, competitions: list[str], overs: int) -> None:
    shown = [] if competitions == [fmt] else competitions  # "ODI" alone would repeat the matches chip
    chips = "".join(f'<span class="chip">{escape(c)}</span>' for c in shown)
    html(f"""<div class="hero">
  <div class="hero-eyebrow">Men's cricket · machine learning</div>
  <div class="hero-title" role="heading" aria-level="1">Cricket Score &amp; Outcome Predictor</div>
  <div class="hero-sub">Project a first-innings total, estimate the chasing side's chances, and find the most
  similar situations in ball-by-ball history.</div>
  <div class="chips"><span class="chip">{n_matches:,} {escape(fmt)} matches</span>
  <span class="chip">{overs}-over innings</span>{chips}</div>
</div>""")


def eyebrow(text: str) -> None:
    html(f'<div class="eyebrow">{escape(text)}</div>')


def score_board(preds, runs: int, wickets: int, over: int, full_overs: int) -> None:
    """Headline projection (main model) plus every model's prediction and ± test-MAE range on one scale."""
    lo = min(preds["predicted"] - preds["test_mae"]) - 5
    hi = max(preds["predicted"] + preds["test_mae"]) + 5
    pos = lambda v: (v - lo) / (hi - lo) * 100  # noqa: E731
    main = preds.iloc[0]
    rows = []
    for i, r in enumerate(preds.itertuples()):
        kind = "main" if i == 0 else ("baseline" if "baseline" in r.model else "")
        name = r.model.replace(" (baseline)", "").replace("Regressor", "").strip()
        left, right = pos(r.predicted - r.test_mae), pos(r.predicted + r.test_mae)
        rows.append(f"""<div class="pred-row {kind}"><span class="pr-name">{escape(name)}</span>
  <div class="pr-track" title="± {r.test_mae:.0f} runs (typical test error)">
    <div class="pr-band" style="left:{left:.1f}%;width:{right - left:.1f}%"></div>
    <div class="pr-dot" style="left:{pos(r.predicted):.1f}%"></div></div>
  <span class="pr-val">{r.predicted:.0f}</span></div>""")
    crr = runs / over
    html(f"""<div class="board">
  <div class="board-head">
    <div><div class="eyebrow">Projected total · {escape(main.model)}</div>
      <div class="big">{main.predicted:.0f}</div>
      <div class="sub" title="± typical error of this model on 2025–26 matches">Likely
        {main.predicted - main.test_mae:.0f}–{main.predicted + main.test_mae:.0f}</div></div>
    <div class="now"><span class="eyebrow">Now</span><b>{runs}/{wickets}</b>{over} of {full_overs} ov · RR {crr:.2f}</div>
  </div>
  <div class="forest">{"".join(rows)}</div>
  <div class="axis"><span>{lo:.0f}</span><span>runs</span><span>{hi:.0f}</span></div>
</div>""")


def win_board(probs: dict, batting_first: str, chasing: str, score: int, wickets: int, overs: float) -> None:
    """Both teams, the target, and a tug-of-war bar per model (red = batting first, green = chaser)."""
    avg = sum(probs.values()) / len(probs)
    leader, chance, side = (chasing, avg, "c") if avg >= 0.5 else (batting_first, 1 - avg, "b")
    if chance < TOO_CLOSE:
        verdict = f"Too close to call — the models average {avg:.0%} for {escape(chasing)}."
    else:
        strength = "slight favourites" if chance < 0.6 else ("favourites" if chance < 0.75 else "strong favourites")
        verdict = (f'<b class="{side}">{escape(leader)}</b> are {strength} — {chance:.0%} on average '
                   "across the three models.")
    bars = []
    for name, p in probs.items():
        bars.append(f"""<div class="win-row"><div class="win-label"><span>{escape(name)}</span>
  <span>{escape(chasing)} {p:.0%}</span></div>
  <div class="win-bar" role="img" aria-label="{escape(name)}: {escape(batting_first)} {1 - p:.0%}, {escape(chasing)} {p:.0%}">
    <span class="b" style="width:{(1 - p) * 100:.1f}%">{1 - p:.0%}</span>
    <span class="c" style="width:{p * 100:.1f}%">{p:.0%}</span></div></div>""")
    html(f"""<div class="board">
  <div class="versus">
    <div class="team bat"><div class="eyebrow">Batting first</div><div class="tname">{escape(batting_first)}</div>
      <div class="sub">{score}/{wickets} · {overs:g} ov</div></div>
    <div class="target"><span class="eyebrow">Target</span><b>{score + 1}</b></div>
    <div class="team chase"><div class="eyebrow">Chasing</div><div class="tname">{escape(chasing)}</div>
      <div class="sub">needs {score + 1} to win</div></div>
  </div>
  <div class="verdict">{verdict}</div>
  {"".join(bars)}
</div>""")


def decision_steps(steps: list[str]) -> None:
    items = "".join(f'<li class="{"leaf" if s.startswith("Leaf") else ""}">{escape(s.replace("Leaf: ", ""))}</li>'
                    for s in steps)
    html(f'<div class="board"><div class="eyebrow">How the decision tree decided</div><ol class="steps">{items}</ol></div>')


def note(markup: str) -> None:
    """On-palette callout. `markup` must already be escaped by the caller (it may contain <b>)."""
    html(f'<div class="note">{markup}</div>')


def stat_cards(items: list[tuple[str, str]]) -> None:
    cards = "".join(f'<div class="stat"><b>{escape(v)}</b><span>{escape(label)}</span></div>' for v, label in items)
    html(f'<div class="stats">{cards}</div>')


def footer() -> None:
    html('<div class="footer">Data: ball-by-ball match data from <a href="https://cricsheet.org">Cricsheet</a>, '
         'used under the Open Data Commons Attribution License (ODC-By). '
         'Predictions are for education only — not for betting.</div>')
