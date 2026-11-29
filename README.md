# Cricket Score and Match Outcome Predictor

University AI project. Machine learning on historical men's cricket — **T20** (IPL, Bangladesh Premier League, T20 Internationals) and **ODI** (One Day Internationals) — to:

1. **Task A – Final first-innings score** from the situation at a checkpoint over (T20: after 6/10/15; ODI: after 10/20/30/40) — **Linear Regression** (+ Ridge/Lasso), compared with Decision Tree and KNN regressors.
2. **Task B – Match outcome at the innings break** (does the chasing team win?) — **Decision Tree**, compared with KNN and Logistic Regression.
3. **Task C – Similar historical situations** — **KNN** nearest neighbours, showing how those matches ended.

Each format has its own models (a 50-over total is a different quantity from a 20-over one). Two front ends use the same models: a **Streamlit app** (local) and a **web version** (FastAPI + static page, deployable to Vercel). Both have a T20/ODI switch, light and dark themes, bundled fonts (work offline) and phone layouts. Full spec: `cricket-score-match-predictor.md`.

**Live:** https://cricket-score-match-predictor.vercel.app · **One-page overview:** [`docs/project-overview.pdf`](docs/project-overview.pdf) (frontend, backend, models and how they fit together).

## Setup and run

Python 3.10+ (tested on 3.13).

```bash
pip install -r requirements-dev.txt   # requirements.txt alone is the slim web-API runtime

cd src
python download.py          # Cricsheet IPL, BPL, T20I, ODI zips -> data/raw/<competition>/
python parse_cricsheet.py   # -> data/processed/matches.csv, balls.csv (all formats, `format` column)
python cleaning.py          # -> matches_clean.csv (name maps, exclusion flags)
python features.py          # -> checkpoints_<fmt>.csv (Task A), innings_break_<fmt>.csv (Task B)
python eda.py               # -> reports/figures/<fmt>/eda_*.png
python train_regression.py  # Task A -> models/<fmt>/score_*.joblib
python train_tree.py        # Task B -> models/<fmt>/win_*.joblib, reports/tree_rules_<fmt>.txt
python train_knn.py         # Task C -> models/<fmt>/similar_situations.joblib
cd ..

pytest                                 # leakage tests, app smoke tests, API tests (both formats)
streamlit run app/streamlit_app.py     # Streamlit app
uvicorn index:app --reload             # web version at http://127.0.0.1:8000
```

Notebooks: `notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb` walk through the data, results and saved charts (set `REGENERATE = True` to re-run the scripts).

If a download fails, put the zips from https://cricsheet.org/downloads/ (`ipl_male_json.zip`, `bpl_male_json.zip`, `t20s_male_json.zip`, `odis_male_json.zip`) into `data/raw/` yourself and run `download.py` again (it unzips existing files). After changing code in `src/`, restart the Streamlit server (it does not reload imported modules).

## Project layout

| Path | What it does |
|---|---|
| `src/config.py` | Paths, seed, `FORMATS` (overs, checkpoints, competitions per format), time-split cut-offs, team/venue name maps |
| `src/parse_cricsheet.py` | Cricsheet JSON → `matches.csv` (one row per match) and `balls.csv` (one row per delivery) |
| `src/cleaning.py` | Name normalization, exclusion flags (`valid_task_a`, `valid_task_b`) using each format's innings length |
| `src/features.py` | Checkpoint rows, leakage-safe history features (computed within each format), preprocessing |
| `src/baselines.py` | Mean score, run-rate projection, majority class, always-chaser-wins |
| `src/evaluate.py` | Time split, GroupKFold tuning, metrics, `reports/results.csv` (with `format` column), k-curve plots |
| `src/train_regression.py` / `train_tree.py` / `train_knn.py` | Tasks A / B / C, looped over both formats |
| `src/predict.py` | Loads one format's models; predictions, tree decision path, nearest situations |
| `src/plot_style.py` | Matplotlib theme for every chart (Scoreboard colours, cream background) |
| `app/streamlit_app.py`, `app/ui.py` | Streamlit app: format switch + tabs Score, Win chance, Similar, Analysis; light/dark CSS |
| `index.py` | Web API (`/api/meta`, `/api/score`, `/api/similar`, `/api/win`, `/api/analysis`, `/api/figure/...`; docs at `/api/docs`) |
| `public/` | Web front end (HTML/CSS/JS, same design as the Streamlit app) and bundled fonts |
| `notebooks/` | EDA and modeling walkthroughs (executed, with outputs) |
| `tests/` | Leakage tests, checkpoint counting (T20 and ODI), app smoke tests for every competition, API tests |

### Deploying the web version (Vercel)

Streamlit needs a long-running server, so Vercel hosts the web version instead: `index.py` runs as a Python function, `public/` is served by the CDN. `requirements.txt` pins the library versions the models were saved with (scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.2); `.python-version` selects Python 3.13; `vercel.json` keeps the app, notebooks and tests out of the function bundle. The only data file it needs, `data/processed/matches_clean.csv` (1.8 MB), is committed. If you retrain with different library versions, update the pins before deploying.

The Vercel project is connected to this GitHub repository: every push to `main` deploys to production, and other branches get a preview URL. API documentation is served at `/api/docs`.

## Data and scope

Source: [Cricsheet](https://cricsheet.org) ball-by-ball JSON, men's matches only: **7,995 matches, 2.62 million deliveries**.

| Format | Competition | Matches | Seasons |
|---|---|---|---|
| T20 | IPL | 1,243 | 2008–2026 |
| T20 | BPL | 469 | 2012–2026 |
| T20 | T20 Internationals (official, 110 teams incl. associates) | 3,657 | 2005–2026 |
| ODI | One Day Internationals | 2,626 | 2002–2026 |

- License: the zips ship with the **Open Data Commons Attribution License (ODC-By)**; Cricsheet is credited in the app and must be credited in the report.
- `season` = calendar year the match was played (Cricsheet mixes `"2007/08"` and `2009` styles; raw value kept as `season_raw`).
- History statistics (venue average, team form, strength, head-to-head) are computed **within each format** — India's ODI form says little about its T20 form, and an ODI venue average is meaningless for a T20.

**Cleaning decisions** (counts per competition: BPL / IPL / ODI / T20I)

| Case | Count | Task A (score) | Task B (outcome) |
|---|---|---|---|
| No result | 0 / 9 / 103 / 81 | kept if first innings finished | excluded |
| Tie | 3 / 16 / 27 / 38 | kept | excluded (chase ended level) |
| Rain-affected (D/L) | 3 / 23 / 225 / 129 | kept if first innings complete | excluded |
| Chase shortened | 3 / 34 / 310 / 239 | kept if first innings complete | excluded |
| First innings not complete (reduced overs) | 2 / 28 / 213 / 210 | excluded | excluded |
| **Usable** | | **467 / 1,215 / 2,413 / 3,436** | **463 / 1,183 / 2,184 / 3,270** |

- IPL renames merged: Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Bengaluru, Rising Pune Supergiants → Supergiant. Deccan Chargers / Sunrisers and Gujarat Lions / Titans are different franchises and kept apart. Swaziland → Eswatini.
- BPL franchises change name and owner almost every season with no clear lineage, so BPL names are kept as-is.
- Venue variants merged (e.g. Chinnaswamy Bangalore/Bengaluru, Feroz Shah Kotla → Arun Jaitley, St George's Park Port Elizabeth → Gqeberha). Same-name grounds in different cities (National Stadium Karachi / Hamilton, four Nehru Stadiums) are deliberately **not** merged.
- "Retired hurt" is not counted as a wicket.
- Parser self-check: in 7,247 of 7,248 full-length chases Cricsheet's target equals first-innings runs + 1. The exception (UAE v Bhutan, 2024, target 169 vs 166 + 1) is most likely penalty runs not attached to a delivery; left as is.

## Method

- **Checkpoints**: one row per match per checkpoint (not every ball, which would create thousands of near-duplicate rows). Innings already all out before a checkpoint are skipped there.
- **Leakage prevention**: venue average, team batting/bowling form (last 10), team strength (win rate, last 10) and head-to-head use only matches on a **strictly earlier date** (`features.prior_mean`); tested in `tests/test_features.py`. Task A uses no second-innings data; Task B uses only the complete first innings plus pre-match history. Match IDs and team/venue names are never numeric features.
- **Split**: by time, same cut-offs for both formats — train ≤2023, validation 2024, test 2025–2026. Hyper-parameters tuned with `GridSearchCV` + `GroupKFold(5)` grouped by `match_id` on the training seasons only. The chosen settings are refit on train + validation and the test set is used once.
- **Preprocessing** in a scikit-learn `Pipeline`: median imputation, `StandardScaler` (KNN, linear and logistic models — fitted on training data only), one-hot `competition` / `toss_decision`. Trees use unscaled features so their rules read in runs.

## Results (test seasons 2025–2026, evaluated once)

### Task A – MAE in runs

**T20** (IPL + BPL + T20I)

| Model | Over 6 | Over 10 | Over 15 | All: MAE | RMSE | R² |
|---|---|---|---|---|---|---|
| Mean baseline | 38.1 | 37.9 | 36.5 | 37.5 | 47.1 | −0.01 |
| Run-rate projection | 27.8 | 20.4 | 12.8 | 20.4 | 26.8 | 0.67 |
| **Linear Regression** (Ridge/Lasso identical) | **22.6** | **17.3** | **11.7** | **17.2** | **22.5** | **0.77** |
| Decision Tree Regressor (depth 8, leaf 100) | 23.2 | 18.5 | 12.3 | 18.0 | 23.7 | 0.75 |
| KNN Regressor (k=31, distance) | 22.5 | 18.2 | 12.9 | 17.9 | 23.3 | 0.75 |

**ODI**

| Model | Over 10 | Over 20 | Over 30 | Over 40 | All: MAE | RMSE | R² |
|---|---|---|---|---|---|---|---|
| Mean baseline | 55.9 | 55.9 | 55.0 | 50.5 | 54.4 | 67.6 | −0.02 |
| Run-rate projection | 65.8 | 48.7 | 41.7 | 28.7 | 46.7 | 58.8 | 0.23 |
| **Linear Regression** (Ridge/Lasso identical) | **46.8** | **37.5** | **27.7** | **17.8** | **32.8** | **43.5** | **0.58** |
| Decision Tree Regressor (leaf 50) | 48.1 | 39.2 | 29.2 | 19.7 | 34.4 | 45.6 | 0.54 |
| KNN Regressor (k=31, distance) | 48.0 | 38.7 | 29.5 | 19.0 | 34.2 | 45.2 | 0.54 |

### Task B – chasing team wins?

| Format | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| T20 | Majority / always-chaser baseline | 0.530 | 0.530 | 1.000 | 0.693 | 0.500 |
| T20 | Toss-winner-wins baseline | 0.530 | 0.551 | 0.611 | 0.579 | 0.525 |
| T20 | **Decision Tree** (gini, depth 4, leaf 50) | 0.757 | 0.801 | 0.721 | 0.759 | 0.834 |
| T20 | KNN (k=151, distance, manhattan) | 0.767 | 0.814 | 0.728 | 0.768 | 0.864 |
| T20 | Logistic Regression (C=0.1) | 0.781 | 0.817 | 0.756 | 0.785 | 0.868 |
| ODI | Majority / always-chaser baseline | 0.490 | 0.490 | 1.000 | 0.657 | 0.500 |
| ODI | Toss-winner-wins baseline | 0.479 | 0.475 | 0.596 | 0.528 | 0.482 |
| ODI | **Decision Tree** (gini, depth 4, leaf 50) | 0.688 | 0.685 | 0.670 | 0.677 | 0.741 |
| ODI | KNN (k=151, distance, manhattan) | 0.719 | 0.708 | 0.723 | 0.716 | 0.757 |
| ODI | Logistic Regression (C=10) | 0.703 | 0.699 | 0.691 | 0.695 | 0.770 |

**T20 accuracy by competition** (test, Decision Tree / KNN / Logistic Regression): IPL 0.62 / 0.69 / 0.69 · BPL 0.76 / 0.72 / 0.80 · T20I between full members 0.72 / 0.72 / 0.75 · other T20Is 0.79 / 0.80 / 0.80. The overall T20 figure is lifted by one-sided associate-nation matches (799 of 1,177 test matches); for evenly matched IPL games the models are only ~65–70% right.

### Task C – similar situations

k chosen on the validation season (`reports/figures/<fmt>/taskC_k_curve.png`). On the test seasons, the average final score of the k nearest past situations has MAE **18.8 runs (T20, k=15)** and **33.4 runs (ODI, k=20)**; the neighbours' majority result is right **68%** (T20) and **63%** (ODI) of the time.

All numbers: `reports/results.csv` (validation and test rows, `format` column). Figures: `reports/figures/T20/`, `reports/figures/ODI/`.

## Interpretation and limitations

- **Error shrinks with the checkpoint** in both formats (T20 MAE 22.6 → 11.7; ODI 46.8 → 17.8 runs), as expected: more of the innings is already known.
- **Linear regression beats tree and KNN** on Task A in both formats. The final score is close to additive in runs-so-far and the run-rate projection, which a linear model fits directly; trees predict in steps and KNN averages neighbours.
- **ODI is harder to project early**: after 10 overs the simple run-rate projection is worse than the plain mean (65.8 vs 55.9 MAE), because ODI teams pace their innings and accelerate late. The models learn this and still beat both baselines.
- **Outcome**: the tree's main split is the **target** in both formats (importance 0.81 T20, 0.72 ODI). In ODIs, head-to-head record is the second most important (0.18) — long-standing differences between international teams matter more than in franchise T20. Toss adds almost nothing.
- **No sign of leakage**: no model above 85%; the higher T20 accuracy is explained by mismatched associate games (see per-competition table), not by future information.
- **Scoring inflation**: IPL first-innings averages jumped from ~170 to ~190+ from 2023 (`reports/figures/T20/eda_2_venue_and_season.png`), so the test seasons are higher-scoring than most training data and very high innings are under-predicted.
- Small ODI validation/test samples (68 / 192 matches for Task B), no player-level data (who is still batting, bowlers' remaining overs), no pitch/weather information, simple "form" features, BPL franchise names not linked across seasons, T20I mixes full members with associate nations.

## Credit

Data from [Cricsheet](https://cricsheet.org) (ODC-By). Predictions are for education only, not for betting.
