// Front end for the Vercel version. Talks to index.py (/api/*); mirrors app/streamlit_app.py + app/ui.py.
"use strict";

// Starting values for the inputs, typical for each format (same as the Streamlit app).
const DEFAULTS = {
  T20: { runs: 85, wickets: 2, runs_last_5: 45, inn_score: 175, inn_wickets: 6 },
  ODI: { runs: 110, wickets: 2, runs_last_5: 30, inn_score: 280, inn_wickets: 7 },
};
const TOO_CLOSE = 0.53;              // below this average win chance for either side, don't name a favourite
const FAR_NEIGHBOUR_DISTANCE = 1.0;  // standardized units; normal inputs have neighbours around 0.2-0.4
const FIGURE_GROUPS = { eda_: "Exploratory data analysis", taskA_: "Task A · score regression",
  taskB_: "Task B · match outcome", taskC_: "Task C · similar situations" };

const $ = (sel) => document.querySelector(sel);
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const r0 = (v) => Math.round(v).toString();

const state = { fmt: "T20", meta: {}, analysis: {}, seq: { score: 0, win: 0 } };
const fScore = $("#form-score"), fWin = $("#form-win");

async function api(path, params) {
  const res = await fetch(`${path}?${new URLSearchParams(params)}`);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join("; ") : d || `HTTP ${res.status}`);
  }
  return body;
}

function setOptions(select, values, preferred) {
  const keep = values.includes(preferred) ? preferred : values.includes(select.value) ? select.value : values[0];
  select.innerHTML = values.map((v) => `<option>${esc(v)}</option>`).join("");
  select.value = keep;
}

function debounce(fn, ms = 200) {
  let t;
  return () => { clearTimeout(t); t = setTimeout(fn, ms); };
}

function showStatus(msg) {
  $("#status").innerHTML = msg ? `<div class="error">${esc(msg)}</div>` : "";
}

// ---------- form wiring ----------
function syncScoreForm() {
  const m = state.meta[state.fmt], c = fScore.competition.value;
  setOptions(fScore.venue, m.competitions[c].venues);
  const teams = m.competitions[c].teams;
  setOptions(fScore.batting, teams);
  setOptions(fScore.bowling, teams.filter((t) => t !== fScore.batting.value));
  clampLastFive();
}

function clampLastFive() {
  // last-5 values can't exceed the totals; runs while typing, so the API never sees e.g. 20 runs with 45 in the last 5
  for (const [total, last5] of [[fScore.runs, fScore.runs_last_5], [fScore.wickets, fScore.wickets_last_5]]) {
    if (total.value === "" || !total.checkValidity()) continue;
    last5.max = total.value;
    if (+last5.value > +total.value) last5.value = total.value;
  }
}

function checkOvers() {
  // 18.3 = 18 overs and 3 balls, so the digit after the dot can only be 0-5 (the API checks this too)
  const balls = Math.round((+fWin.overs.value * 10) % 10);
  fWin.overs.setCustomValidity(balls > 5 ? "the part after the dot is balls, 0–5 (18.3 = 18 overs and 3 balls)" : "");
}

function syncWinForm() {
  const m = state.meta[state.fmt], c = fWin.competition.value;
  setOptions(fWin.venue, m.competitions[c].venues);
  const teams = m.competitions[c].teams;
  setOptions(fWin.batting_first, teams);
  setOptions(fWin.chasing, teams.filter((t) => t !== fWin.batting_first.value));
  setOptions(fWin.toss_winner, [fWin.batting_first.value, fWin.chasing.value]);
}

function resetForms(m) {
  const d = DEFAULTS[state.fmt];
  for (const f of [fScore, fWin]) {
    setOptions(f.competition, Object.keys(m.competitions));
  }
  setOptions(fScore.over, m.checkpoints.map(String), String(m.checkpoints[1]));
  Object.assign(fScore.runs, { max: m.score_max, value: d.runs });
  fScore.wickets.value = d.wickets;
  fScore.runs_last_5.value = Math.min(d.runs, d.runs_last_5);
  fScore.wickets_last_5.value = 1;
  Object.assign(fWin.score, { max: m.score_max + 20, value: d.inn_score });
  fWin.wickets.value = d.inn_wickets;
  Object.assign(fWin.overs, { max: m.overs, value: m.overs.toFixed(1) });
  $("#overs-hint").textContent = `Cricket notation: ${m.overs - 2}.3 = ${m.overs - 2} overs and 3 balls. ` +
    `Below ${m.overs} only if all out.`;
  const k = $("#k");
  k.value = m.similar_k;
  $("#k-value").textContent = m.similar_k;
  syncScoreForm();
  syncWinForm();
}

function formValues(form) {
  return Object.fromEntries(new FormData(form).entries());
}

function checkInputs(form, result) {
  // On a bad field: say which one and why, and dim the result (it no longer matches the inputs).
  const bad = [...form.querySelectorAll("input[type=number]")].find((i) => i.value === "" || !i.checkValidity());
  const box = form.querySelector(".form-error");
  result.classList.toggle("loading", Boolean(bad));
  if (!bad) {
    box.textContent = "";
    return true;
  }
  const label = bad.closest("label").firstChild.textContent.trim();
  box.textContent = `${label}: ${bad.value === "" ? "enter a number" : bad.validationMessage}`;
  return false;
}

// ---------- renderers (ported from app/ui.py) ----------
function scoreBoard(preds, runs, wickets, over, fullOvers) {
  const lo = Math.min(...preds.map((p) => p.predicted - p.test_mae)) - 5;
  const hi = Math.max(...preds.map((p) => p.predicted + p.test_mae)) + 5;
  const pos = (v) => ((v - lo) / (hi - lo)) * 100;
  const main = preds[0];
  const rows = preds.map((p, i) => {
    const kind = i === 0 ? "main" : p.model.includes("baseline") ? "baseline" : "";
    const name = p.model.replace(" (baseline)", "").replace("Regressor", "").trim();
    const left = pos(p.predicted - p.test_mae), right = pos(p.predicted + p.test_mae);
    return `<div class="pred-row ${kind}"><span class="pr-name">${esc(name)}</span>
      <div class="pr-track" title="± ${r0(p.test_mae)} runs (typical test error)">
        <div class="pr-band" style="left:${left.toFixed(1)}%;width:${(right - left).toFixed(1)}%"></div>
        <div class="pr-dot" style="left:${pos(p.predicted).toFixed(1)}%"></div></div>
      <span class="pr-val">${r0(p.predicted)}</span></div>`;
  });
  return `<div class="board">
    <div class="board-head">
      <div><div class="eyebrow">Projected total · ${esc(main.model)}</div>
        <div class="big">${r0(main.predicted)}</div>
        <div class="sub" title="± typical error of this model on 2025–26 matches">Likely
          ${r0(main.predicted - main.test_mae)}–${r0(main.predicted + main.test_mae)}</div></div>
      <div class="now"><span class="eyebrow">Now</span><b>${runs}/${wickets}</b>${over} of ${fullOvers} ov · RR ${(runs / over).toFixed(2)}</div>
    </div>
    <div class="forest">${rows.join("")}</div>
    <div class="axis"><span>${r0(lo)}</span><span>runs</span><span>${r0(hi)}</span></div>
  </div>`;
}

function winBoard(probs, battingFirst, chasing, score, wickets, overs) {
  const values = Object.values(probs);
  const avg = values.reduce((a, b) => a + b, 0) / values.length;
  const [leader, chance, side] = avg >= 0.5 ? [chasing, avg, "c"] : [battingFirst, 1 - avg, "b"];
  let verdict;
  if (chance < TOO_CLOSE) {
    verdict = `Too close to call — the models average ${pct(avg)} for ${esc(chasing)}.`;
  } else {
    const strength = chance < 0.6 ? "slight favourites" : chance < 0.75 ? "favourites" : "strong favourites";
    verdict = `<b class="${side}">${esc(leader)}</b> are ${strength} — ${pct(chance)} on average across the three models.`;
  }
  const bars = Object.entries(probs).map(([name, p]) => `<div class="win-row">
    <div class="win-label"><span>${esc(name)}</span><span>${esc(chasing)} ${pct(p)}</span></div>
    <div class="win-bar" role="img" aria-label="${esc(name)}: ${esc(battingFirst)} ${pct(1 - p)}, ${esc(chasing)} ${pct(p)}">
      <span class="b" style="width:${((1 - p) * 100).toFixed(1)}%">${pct(1 - p)}</span>
      <span class="c" style="width:${(p * 100).toFixed(1)}%">${pct(p)}</span></div></div>`);
  return `<div class="board">
    <div class="versus">
      <div class="team bat"><div class="eyebrow">Batting first</div><div class="tname">${esc(battingFirst)}</div>
        <div class="sub">${score}/${wickets} · ${overs} ov</div></div>
      <div class="target"><span class="eyebrow">Target</span><b>${score + 1}</b></div>
      <div class="team chase"><div class="eyebrow">Chasing</div><div class="tname">${esc(chasing)}</div>
        <div class="sub">needs ${score + 1} to win</div></div>
    </div>
    <div class="verdict">${verdict}</div>
    ${bars.join("")}
  </div>`;
}

function decisionSteps(steps) {
  const items = steps.map((s) => `<li class="${s.startsWith("Leaf") ? "leaf" : ""}">${esc(s.replace("Leaf: ", ""))}</li>`);
  return `<div class="board"><div class="eyebrow">How the decision tree decided</div><ol class="steps">${items.join("")}</ol></div>`;
}

function table(columns, rows) {
  const head = columns.map((c) => `<th class="${c.num ? "num" : ""}" ${c.help ? `title="${esc(c.help)}"` : ""}>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => `<tr>${columns.map((c) => {
    const v = c.value(r);
    return `<td class="${c.num ? "num" : ""}">${v == null ? "—" : esc(v)}</td>`;
  }).join("")}</tr>`).join("");
  return `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
}

// ---------- data refresh ----------
async function refreshScore() {
  if (!checkInputs(fScore, $("#score-board"))) return;
  const seq = ++state.seq.score;
  const v = formValues(fScore);
  const params = { fmt: state.fmt, ...v };
  const k = $("#k").value;
  $("#score-board").classList.add("loading");
  try {
    const [score, sim] = await Promise.all([api("/api/score", params), api("/api/similar", { ...params, k })]);
    if (seq !== state.seq.score) return;  // a newer request is on its way
    showStatus("");
    const m = state.meta[state.fmt];
    $("#score-board").innerHTML = scoreBoard(score.predictions, +v.runs, +v.wickets, +v.over, m.overs);
    const c = score.context;
    $("#score-caption").textContent = `Context used: venue average ${r0(c.venue_avg)} · ${v.batting} recent ` +
      `batting-first average ${r0(c.batting_form)} · ${v.bowling} recent runs conceded ${r0(c.bowling_form)}. ` +
      "Bands show each model's typical error at this over.";
    renderSimilar(sim, v);
  } catch (err) {
    if (seq === state.seq.score) showStatus(`Could not get a prediction: ${err.message}`);
  } finally {
    if (seq === state.seq.score) $("#score-board").classList.remove("loading");
  }
}

function renderSimilar(sim, v) {
  $("#similar-note").innerHTML = `Past innings most like <b>${esc(v.runs)}/${esc(v.wickets)} after ${esc(v.over)} overs</b> ` +
    `(${esc(v.runs_last_5)} runs and ${esc(v.wickets_last_5)} wicket(s) in the last 5 overs, venue average ` +
    `${r0(sim.venue_avg)}). Change the situation on the Score tab.`;
  const far = Math.min(...sim.rows.map((r) => r.distance)) > FAR_NEIGHBOUR_DISTANCE;
  $("#similar-warning").innerHTML = far ? `<div class="warn">No past innings was really like this one, so the matches
    below are only loosely similar (see the distance column).</div>` : "";
  const s = sim.stats;
  $("#similar-stats").innerHTML = [
    [r0(s.mean), "average final score"], [`${s.min}–${s.max}`, "range of final scores"],
    [s.bat_first_won == null ? "—" : pct(s.bat_first_won), "won by the team batting first"],
  ].map(([val, label]) => `<div class="stat"><b>${esc(val)}</b><span>${esc(label)}</span></div>`).join("");
  $("#similar-table").innerHTML = table([
    { label: "Final", num: true, help: "Final first-innings score", value: (r) => r.final_score_inn1 },
    { label: "Winner", value: (r) => r.winner },
    { label: "Then", help: `Score after ${v.over} overs`, value: (r) => `${r.runs_so_far}/${r.wickets_lost}` },
    { label: "Batting", value: (r) => r.batting_team },
    { label: "Bowling", value: (r) => r.bowling_team },
    { label: "Venue", value: (r) => r.venue },
    { label: "Date", value: (r) => r.date },
    { label: "Comp.", value: (r) => r.competition },
    { label: "Last 5 ov", num: true, value: (r) => r.runs_last_5_overs },
    { label: "Distance", num: true, help: "How different from your situation (0 = identical)", value: (r) => r.distance.toFixed(2) },
  ], sim.rows);
}

async function refreshWin() {
  checkOvers();
  if (!checkInputs(fWin, $("#win-board"))) return;
  const seq = ++state.seq.win;
  const v = formValues(fWin);
  const m = state.meta[state.fmt];
  $("#win-warning").innerHTML = +v.overs < m.overs && +v.wickets < 10
    ? `<div class="warn">An innings shorter than ${m.overs} overs should end all out (10 wickets); the models were
       trained on full-length innings only.</div>` : "";
  $("#win-board").classList.add("loading");
  try {
    const res = await api("/api/win", { fmt: state.fmt, ...v });
    if (seq !== state.seq.win) return;
    showStatus("");
    $("#win-board").innerHTML = winBoard(res.probs, v.batting_first, v.chasing, +v.score, +v.wickets, +v.overs);
    $("#win-steps").innerHTML = decisionSteps(res.steps);
  } catch (err) {
    if (seq !== state.seq.win) return;
    $("#win-board").innerHTML = `<div class="error">${esc(err.message)}</div>`;  // e.g. 18.7 overs
    $("#win-steps").innerHTML = "";
  } finally {
    if (seq === state.seq.win) $("#win-board").classList.remove("loading");
  }
}

function figureCaption(name) {
  // eda_3_run_rate_by_over.png -> "run rate by over"
  const words = name.replace(/\.png$/, "").split("_").slice(1);
  return (/^\d+$/.test(words[0]) ? words.slice(1) : words).join(" ");
}

async function loadAnalysis() {
  const fmt = state.fmt;
  try {
    const a = state.analysis[fmt] || (state.analysis[fmt] = await api("/api/analysis", { fmt }));
    if (fmt !== state.fmt) return;
    $("#analysis-title").textContent = `${fmt} models on the 2025–26 test seasons`;
    // MAE: one row per model, one column per checkpoint, sorted by overall error
    const byModel = {};
    for (const r of a.mae) (byModel[r.model] ||= {})[r.checkpoint] = r.mae;
    const models = Object.entries(byModel).sort((x, y) => x[1].all - y[1].all);
    $("#mae-table").innerHTML = table([
      { label: "Model", value: ([name]) => name },
      ...a.checkpoints.map((c) => ({ label: c === "all" ? "All" : `After ${c}`, num: true,
        value: ([, row]) => (row[c] == null ? null : row[c].toFixed(1)) })),
    ], models);
    const metric = (key, label) => ({ label, num: true, value: (r) => (r[key] == null ? null : r[key].toFixed(3)) });
    $("#cls-table").innerHTML = table([{ label: "Model", value: (r) => r.model }, metric("accuracy", "Accuracy"),
      metric("precision", "Precision"), metric("recall", "Recall"), metric("f1", "F1"), metric("roc_auc", "ROC-AUC")],
    a.classification);
    const groups = Object.entries(FIGURE_GROUPS).map(([prefix, title]) => {
      const figs = a.figures.filter((f) => f.startsWith(prefix));
      const imgs = figs.map((f) => `<figure><img loading="lazy" src="/api/figure/${fmt}/${encodeURIComponent(f)}"
        alt="${esc(figureCaption(f))}"><figcaption>${esc(figureCaption(f))}</figcaption></figure>`).join("");
      return `<details><summary>${esc(title)} (${figs.length} chart${figs.length === 1 ? "" : "s"})</summary>
        <div class="figs">${imgs}</div></details>`;
    });
    const rules = a.tree_rules ? `<details><summary>Decision tree rules (export_text)</summary><pre>${esc(a.tree_rules)}</pre></details>` : "";
    $("#figures").innerHTML = groups.join("") + rules;
  } catch (err) {
    showStatus(`Could not load the analysis: ${err.message}`);
  }
}

// ---------- format + tabs ----------
async function selectFormat(fmt) {
  state.fmt = fmt;
  document.querySelectorAll(".segmented button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.fmt === fmt));
  try {
    const m = state.meta[fmt] || (state.meta[fmt] = await api("/api/meta", { fmt }));
    if (fmt !== state.fmt) return;
    showStatus("");
    const comps = Object.keys(m.competitions);
    const chips = [`${m.matches.toLocaleString()} ${fmt} matches`, `${m.overs}-over innings`,
      ...(comps.length === 1 && comps[0] === fmt ? [] : comps)];
    $("#chips").innerHTML = chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("");
    resetForms(m);
    refreshScore();
    refreshWin();
    if (!$("#panel-analysis").hidden) loadAnalysis();
  } catch (err) {
    showStatus(`Could not load the ${fmt} models: ${err.message}`);
  }
}

function selectTab(tab) {
  document.querySelectorAll('[role="tab"]').forEach((t) => {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(`#${t.getAttribute("aria-controls")}`).hidden = !on;
  });
  if (tab.id === "tab-analysis") loadAnalysis();
}

document.querySelectorAll(".segmented button").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.fmt !== state.fmt) selectFormat(b.dataset.fmt);
}));
const tabs = [...document.querySelectorAll('[role="tab"]')];
tabs.forEach((t, i) => {
  t.addEventListener("click", () => selectTab(t));
  t.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    selectTab(next);
  });
});

const scoreLater = debounce(refreshScore), winLater = debounce(refreshWin);
fScore.addEventListener("change", (e) => {
  if (["competition", "batting", "runs", "wickets"].includes(e.target.name)) syncScoreForm();
  scoreLater();
});
fScore.addEventListener("input", (e) => {
  if (e.target.type !== "number") return;
  clampLastFive();
  scoreLater();
});
fWin.addEventListener("change", (e) => {
  if (["competition", "batting_first", "chasing"].includes(e.target.name)) syncWinForm();
  winLater();
});
fWin.addEventListener("input", (e) => { if (e.target.type === "number") winLater(); });
$("#k").addEventListener("input", (e) => { $("#k-value").textContent = e.target.value; scoreLater(); });

selectFormat("T20");
