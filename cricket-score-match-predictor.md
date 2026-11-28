# Cricket Score and Match Outcome Predictor

University AI project spec. Written so it can be given directly to Claude Code to build the project step by step.

---

## 1. Project Summary

Build a machine learning system on historical cricket data that:

1. **Predicts the final first-innings score** of a T20 match from the match situation at a checkpoint (e.g. after 6, 10, or 15 overs) using **Regression** (main), compared against Decision Tree and KNN regressors.
2. **Predicts the match outcome** (does the chasing team win?) using a **Decision Tree** (main), compared against **KNN** and a Logistic Regression baseline.
3. **Finds similar historical match situations** ("matches that looked like this one") using **KNN**, and shows how they ended.

A Streamlit app lets a user enter a match situation and see all predictions plus similar past matches.

**Required algorithms (course requirement):** KNN, Regression, Decision Tree. All three must be implemented, tuned, evaluated, and compared.

---

## 2. Scope Decision (read first)

Pick one scope and keep it fixed. **Recommended: men's T20 matches (IPL + Bangladesh Premier League (BPL), optionally T20 internationals).**

Reasons: T20 matches are short (20 overs) so checkpoints are simple, there are plenty of matches, and BPL is locally relevant.

Mixing leagues makes data more varied (different pitches, scoring levels). Include `competition` as a feature, or train a separate model per competition and compare.

ODI is possible later using checkpoints at overs 10/20/30/40, but start with T20.

---

## 3. Problem Definition

| Task | Type | Main algorithm | Comparison algorithms | Target |
|---|---|---|---|---|
| A. Final first-innings score | Regression | Linear Regression (+ Ridge/Lasso) | Decision Tree Regressor, KNN Regressor | `final_score_inn1` |
| B. Match outcome at innings break | Classification | Decision Tree Classifier | KNN Classifier, Logistic Regression | `chasing_team_won` (0/1) |
| C. Similar situations | KNN retrieval | KNN (nearest neighbours) | n/a | show k nearest past situations + outcomes |

**Optional extension (Phase 2):** in-chase win probability at checkpoints during the second innings, using runs needed, balls left, wickets in hand, and required run rate. Only do this after A, B, and C work.

---

## 4. Data

### 4.1 Primary source: Cricsheet (free ball-by-ball data)

- Website: https://cricsheet.org (downloads page: https://cricsheet.org/downloads/)
- Ball-by-ball data for tens of thousands of matches across Tests, ODIs, T20 internationals, and many leagues including the IPL and BPL.
- Available as JSON, YAML, and CSV zip files. Format documentation: https://cricsheet.org/format/
- **File names and available competitions change over time, so check the downloads page for exact file names** and do not hard-code old ones.
- The data is open, but **you must credit Cricsheet** in your report and app. A redistribution of the data on Hugging Face states it is licensed under CC BY 3.0 with attribution. Confirm the current license on cricsheet.org yourself.
- Recommended: download the **JSON** zips for IPL and BPL (and T20 internationals if wanted), unzip into `data/raw/`, and parse them with Python.

### 4.2 Alternatives and supplements

- Kaggle datasets built from Cricsheet (for example ODI match info + ball-by-ball). Same underlying data, sometimes easier to start with but check their column definitions and dates.
- IEEE DataPort has a match-level dataset of IPL, PSL, and BPL T20 games (2019 onwards) with toss decisions, first-innings scores, and chase results, one row per game. Access may be gated, so do not depend on it.
- ESPNcricinfo Statsguru: useful for checking a few numbers by hand, but scraping it may break its terms; avoid bulk scraping.

### 4.3 What to extract from Cricsheet

**Match-level table (`matches.csv`), one row per match:**
`match_id, date, season, competition, venue, city, team1, team2, toss_winner, toss_decision, batting_first, chasing_team, winner, result_type (normal/tie/no result), win_margin_runs, win_margin_wickets, first_innings_total, second_innings_total`

**Ball-by-ball table (`balls.csv`), one row per delivery:**
`match_id, innings, over, ball, batting_team, bowling_team, batter, bowler, runs_batter, runs_extras, runs_total, is_wicket, wicket_kind`

Then derive cumulative columns per innings: `runs_so_far`, `wickets_so_far`, `balls_bowled`.

**Checkpoint table (`checkpoints.csv`), one row per match per checkpoint** (see Section 5).

> Check the actual JSON structure against the format documentation. In the JSON files, match details such as teams, date, venue, toss and outcome are under an info section, and deliveries are nested under innings, then overs, then deliveries. Write the parser against the real files, not from memory.

### 4.4 Data cleaning issues to handle

- **Team names change** (franchise renames and rebrands). Map old names to a single current name and document the mapping in `src/config.py`.
- **Venue names vary** (the same stadium appears with and without the city). Normalize them.
- **Matches with no result, ties, or super overs / eliminators:** decide how to treat them (recommended: exclude no-result matches; treat ties as excluded or use the super-over winner, but document the choice).
- **Rain-affected or shortened matches** (reduced overs, DLS): exclude them from score regression (or flag them) because the 20-over assumption breaks.
- **Incomplete innings** (all out before 20 overs): `balls_remaining` and final score logic must handle these correctly.
- Women's and men's matches should not be mixed unless you add a `gender` feature; keep it men's only for simplicity.

---

## 5. Features and Checkpoints

### 5.1 Checkpoint design

For each valid match, create **one row per checkpoint** (for T20: after over 6, 10, 15). Add `checkpoint_over` as a feature or train a separate model per checkpoint. Do not use every single ball as a row. That creates thousands of highly correlated rows per match and inflates scores.

### 5.2 Task A features (score regression, first innings)

Only information known at the checkpoint:
- `runs_so_far`, `wickets_lost`, `balls_bowled`, `balls_remaining`
- `current_run_rate`
- `runs_last_5_overs`, `wickets_last_5_overs` (momentum)
- `venue_avg_first_innings` (computed from **earlier matches only**, see 5.4)
- `batting_team_form`: average first-innings score of that team over its last ~10 prior matches
- `bowling_team_form`: average runs conceded by the bowling team over its last ~10 prior matches
- `competition`, `season`

**Target:** `final_score_inn1`.

### 5.3 Task B features (outcome classification, at innings break)

- `target` (= first-innings score + 1)
- `venue_avg_first_innings` (prior matches only)
- `batting_first_team_strength`, `chasing_team_strength` (win % over last ~10 prior matches, or a simple Elo rating)
- `head_to_head_win_pct` (prior matches only, optional)
- `toss_winner_is_chasing_team`, `toss_decision`
- `competition`, `season`
- `first_innings_wickets_lost`, `first_innings_run_rate`

**Target:** `chasing_team_won` (1 if the chasing team won, 0 otherwise).

### 5.4 Leakage rules (very important, check these in your code)

1. **Rolling / venue / team statistics must use only matches played before the current match's date.** Compute them with a shifted expanding or rolling window, never over the whole dataset.
2. **Never include the final score, margin, or winner** in the inputs of any task that is supposed to predict them.
3. **Task A must not use the second innings.** Task B at the innings break may use the complete first innings but nothing from the second.
4. **Do not use `match_id` or team and venue IDs as numeric features.** Use meaningful numeric summaries (venue average, team form) instead. This also helps KNN, where one-hot encoding high-cardinality names is poor.
5. **Split by time, not randomly** (see Section 7). When the same match appears at several checkpoints, all of its rows must stay on the same side of any split (use `GroupKFold` by `match_id`).

---

## 6. Pipeline Steps

### Step 1: Setup
Python 3.10+, virtual environment, `requirements.txt`, project structure from Section 9.

### Step 2: Download and parse
Download Cricsheet zips (Section 4.1), parse JSON into `matches.csv` and `balls.csv`, and save under `data/processed/`. Log how many matches were parsed and how many were skipped and why.

### Step 3: Cleaning
Apply the fixes in Section 4.4. Print summary counts: matches per competition and season, and matches excluded for each reason.

### Step 4: Exploratory Data Analysis (EDA)
Save plots to `reports/figures/`:
- Distribution of first-innings scores (overall and by competition)
- Average score by venue (top venues) and by season
- Run rate by over (scoring pattern across the 20 overs)
- Toss decision and its relationship to winning
- Does batting first or chasing win more often, by competition?
- Correlation heatmap of checkpoint features vs final score
- Boxplot of final score by number of wickets lost at over 10

### Step 5: Feature engineering
Build `checkpoints.csv` and the Task B table, following Section 5 and the leakage rules.

### Step 6: Preprocessing
- Numeric features: `StandardScaler` (**essential for KNN**), fitted on training data only.
- Categorical features (`competition`, `toss_decision`): one-hot encoding.
- Use scikit-learn `Pipeline` and `ColumnTransformer` so preprocessing is part of each model.

### Step 7: Baselines (always include these)
- **Task A:** (1) predict the training-set mean score; (2) **current-run-rate projection**: `runs_so_far + current_run_rate * overs_remaining`. Any ML model should beat these, and if it doesn't, say so.
- **Task B:** (1) always predict the majority class; (2) always predict the chasing team wins (or the toss winner wins).

### Step 8: Models

**A. Regression (score)**
- `LinearRegression` as the main model, plus `Ridge` and `Lasso` (tune alpha).
- Also `DecisionTreeRegressor` and `KNeighborsRegressor` on the same features for a fair comparison.
- Plot predicted vs actual and residuals; report error by checkpoint over (error should shrink as more overs are known).

**B. Decision Tree (outcome)**
- `DecisionTreeClassifier`, tuned with grid search: `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`.
- Deliver: a readable tree plot (limited depth), feature importance chart, and text rules via `export_text`.
- Compare with `KNeighborsClassifier` (tune k, weights, metric) and `LogisticRegression`.

**C. KNN similar-situations**
- Fit `NearestNeighbors` on scaled checkpoint features.
- For a user's input, return the k most similar historical situations: match, date, teams, venue, score at that over, final score, and who won.
- Plot accuracy / RMSE vs k to justify the chosen k.

### Step 9: Hyperparameter tuning
`GridSearchCV` / `RandomizedSearchCV` with `GroupKFold(n_splits=5)` grouped by `match_id`, on the training period only.

### Step 10: Final evaluation
Evaluate once on the held-out most recent seasons (the test set). Never tune on the test set.

### Step 11: Interpretation
- Which features matter most for the tree? Compare with cricket intuition (wickets in hand, run rate, venue, target).
- Where do the models fail (very high-scoring or collapsing innings)?
- How does error change with the checkpoint over?
- Limitations: no player-level data, no weather/pitch condition, small BPL sample, the "form" features are simple.

### Step 12: App and saving
Save fitted pipelines with `joblib` to `models/`, then build the Streamlit app (Section 11).

---

## 7. Evaluation

### 7.1 Split strategy (important)
- **Time-based split**: for example train on earlier seasons, validate on the next season, and test on the most recent season(s). Pick cut-offs after you see how many matches each season has, and write them in `src/config.py`.
- A random split lets the model "see the future" (same teams, same season form, same venue conditions), which gives optimistic results.
- Use `GroupKFold` by `match_id` inside the training period for tuning.

### 7.2 Metrics

**Regression (Task A):** MAE (in runs, the easiest to explain), RMSE, R². Report separately per checkpoint (over 6, 10, 15).

**Classification (Task B):** accuracy, precision, recall, F1, confusion matrix, and ROC-AUC. Compare accuracy against the baselines in Step 7.

### 7.3 Realistic expectations
- Score prediction gets noticeably better the later the checkpoint, because more of the innings is already known.
- Match outcome prediction in T20 is hard, since the game has a lot of randomness. In one published study on IPL first-innings totals and outcomes, the best model, logistic regression, reached about 70% accuracy, so do not expect near-perfect results.
- **If a model reports accuracy in the 90s, suspect data leakage** (re-check Section 5.4) rather than celebrating. Some papers report very high accuracies for tuned decision trees, but treat such numbers with caution unless the split and features are clearly leak-free.
- Honest, modest results with a clean method score better than suspiciously high ones.

### 7.4 Comparison tables for the report

**Task A**

| Model | Checkpoint | MAE | RMSE | R² |
|---|---|---|---|---|
| Mean baseline | all | | | |
| Run-rate projection | all | | | |
| Linear / Ridge / Lasso | 6, 10, 15 | | | |
| Decision Tree Regressor | 6, 10, 15 | | | |
| KNN Regressor | 6, 10, 15 | | | |

**Task B**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | | | | | |
| Decision Tree | | | | | |
| KNN | | | | | |
| Logistic Regression | | | | | |

---

## 8. Tech Stack

- Python 3.10+
- pandas, numpy
- scikit-learn
- matplotlib, seaborn (optionally plotly)
- joblib
- Streamlit
- pytest
- Jupyter

`requirements.txt` starting point:

```
pandas
numpy
scikit-learn
matplotlib
seaborn
plotly
joblib
streamlit
pytest
jupyter
requests
```

---

## 9. Recommended Project Structure

```
cricket-predictor/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # Cricsheet zips and unzipped JSON (never edited)
│   └── processed/            # matches.csv, balls.csv, checkpoints.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── config.py             # paths, seeds, split cut-offs, team/venue name maps, checkpoints
│   ├── download.py           # download Cricsheet files
│   ├── parse_cricsheet.py    # JSON -> matches.csv, balls.csv
│   ├── cleaning.py
│   ├── features.py           # checkpoints + leakage-safe rolling features
│   ├── baselines.py
│   ├── train_regression.py
│   ├── train_tree.py
│   ├── train_knn.py
│   ├── evaluate.py           # metrics, plots, comparison tables
│   └── predict.py            # load models, predict, nearest situations
├── app/
│   └── streamlit_app.py
├── models/                   # saved .joblib files
├── reports/
│   ├── figures/
│   └── results.csv
└── tests/
    └── test_features.py      # include a test that rolling stats never use future matches
```

---

## 10. Streamlit App

**Tab 1: Score predictor.** Inputs: competition, venue, batting team, bowling team, current over, score, wickets, runs in the last 5 overs. Output: predicted final score from Linear Regression, Decision Tree, and KNN, shown next to the simple run-rate projection, with a suggested range based on the model's MAE.

**Tab 2: Win predictor.** Inputs: first-innings score, venue, teams, toss decision. Output: chasing-team win probability from the tree and KNN, with the tree's decision path or top features.

**Tab 3: Similar situations.** Table of the k nearest historical situations from KNN with their final scores and results.

**Tab 4: Analysis.** EDA charts, model comparison tables, and feature importance.

Add a footer crediting Cricsheet, and a disclaimer that predictions are for education only and not for betting.

---

## 11. Report / Presentation Outline

1. Introduction and motivation
2. Problem statement and objectives (the three tasks)
3. Related work (brief; cricket score and outcome prediction studies)
4. Dataset: Cricsheet, scope, size, cleaning decisions, attribution
5. EDA findings
6. Feature engineering and leakage prevention
7. Methodology: Linear/Ridge/Lasso, Decision Tree, KNN, tuning, time-based split
8. Results: comparison tables, plots, feature importance, error by checkpoint
9. Discussion: why models behave as they do, randomness of T20, limitations
10. App demo screenshots
11. Conclusion and future work (player-level features, pitch/weather, in-chase win probability, ODI/Test formats)
12. References and data credit

**Presentation tip:** be ready to explain in plain words how a decision tree splits, how KNN picks neighbours and why scaling matters, and why the time-based split is used.

---

## 12. Suggested Timeline

| Phase | Work |
|---|---|
| Day 1 | Download data, parse JSON into tables |
| Day 2 | Cleaning + EDA |
| Day 3 | Checkpoints and leakage-safe features |
| Day 4 | Baselines + regression models (Task A) |
| Day 5 | Decision Tree + KNN classifiers (Task B), KNN similar situations (Task C) |
| Day 6 | Tuning, final test evaluation, comparison tables |
| Day 7 | Streamlit app |
| Day 8-9 | Report, slides, tests, polish |

---

## 13. Instructions for Claude Code (paste or point Claude Code at this file)

> You are helping me build a university AI project: **Cricket Score and Match Outcome Predictor**, as described in this file. Follow it step by step.
>
> Rules:
> 1. Use the structure in Section 9. Put paths, seeds, split cut-offs, checkpoint overs, and team/venue name maps in `src/config.py`.
> 2. Download Cricsheet data using the actual file names on https://cricsheet.org/downloads/ (check the page; do not guess file names). Parse the JSON by inspecting a real file first. If a download fails, tell me and I will download the files manually into `data/raw/`.
> 3. Do not fabricate data. Never present synthetic data as real.
> 4. **Prevent leakage**: all venue/team/head-to-head statistics must use only matches before the current match date. Add a test for this. Never use final score, margin, or winner as input features for the task that predicts them.
> 5. Use a **time-based train/validation/test split** and `GroupKFold` by `match_id` for tuning. Use the test set only once for final evaluation.
> 6. Use scikit-learn `Pipeline` and `ColumnTransformer`. Fit scalers and encoders on training data only. Scale numeric features for KNN.
> 7. Implement baselines (mean, run-rate projection, majority class) and all three required algorithms: Regression, Decision Tree, KNN. Compare them in tables saved to `reports/results.csv`.
> 8. Save all figures to `reports/figures/`. Add short comments explaining non-obvious steps so I can explain them in my presentation.
> 9. Work in this order, and stop after each stage to show me the results: (a) setup + download + parsing, (b) cleaning + EDA, (c) checkpoints + features + leakage test, (d) baselines + regression, (e) Decision Tree + KNN classifiers, (f) KNN similar situations, (g) tuning + final evaluation, (h) Streamlit app, (i) README + tests.
> 10. Be honest about weak results and suspiciously high ones. If accuracy looks too good, investigate leakage before reporting it.

**First prompt to give Claude Code:**

> Read `cricket-score-match-predictor.md`. Start with stage (a): create the project structure, `requirements.txt`, and `src/config.py`. Then open https://cricsheet.org/downloads/, find the current JSON zip files for the IPL and the Bangladesh Premier League, download and unzip them into `data/raw/`, inspect one match file to confirm its JSON structure, and write `src/parse_cricsheet.py` to produce `data/processed/matches.csv` and `data/processed/balls.csv`. Print how many matches were parsed and any that were skipped, with reasons.

---

## 14. Quality Checklist (before submission)

- [ ] Cricsheet credited in the report and the app
- [ ] Scope (format, competitions, seasons) clearly stated
- [ ] Team and venue names normalized; exclusions (no result, rain-shortened) documented
- [ ] Rolling/venue/team features use only past matches (with a test)
- [ ] Time-based split used, and the test set touched only once
- [ ] Baselines included and compared
- [ ] KNN features scaled; k chosen from a plot
- [ ] All three algorithms implemented, tuned, and compared on both tasks where applicable
- [ ] MAE/RMSE/R² per checkpoint; accuracy/F1/ROC-AUC for outcome
- [ ] Limitations and randomness of T20 discussed honestly
- [ ] App runs from a clean install (`pip install -r requirements.txt`, then `streamlit run app/streamlit_app.py`)
- [ ] README with setup and run instructions
- [ ] You can explain every algorithm and every part of the code
