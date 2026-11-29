"""Step 4: exploratory plots per format, saved to reports/figures/<format>/. Run after features.py."""
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import plot_style  # noqa: F401  (Scoreboard chart theme)
from config import FIGURES_DIR, FORMATS, PROCESSED_DIR, format_dir


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def eda_format(fmt: str, m: pd.DataFrame, balls: pd.DataFrame) -> None:
    out = format_dir(FIGURES_DIR, fmt)
    a = m[m["valid_task_a"]]
    b = m[m["valid_task_b"]]
    cp = pd.read_csv(PROCESSED_DIR / f"checkpoints_{fmt}.csv")

    # 1. First-innings score distribution
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(a["first_innings_total"], bins=30, ax=ax[0]).set(title="First-innings totals (all)", xlabel="runs")
    sns.kdeplot(data=a, x="first_innings_total", hue="competition", common_norm=False, ax=ax[1])
    ax[1].set(title="By competition", xlabel="runs")
    save(fig, out / "eda_1_score_distribution.png")

    # 2. Average score by venue (top 15 by matches) and by season
    top = a.groupby("venue")["first_innings_total"].agg(["mean", "size"]).query("size >= 15")
    top = top.sort_values("size", ascending=False).head(15).sort_values("mean")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].barh([v[:40] for v in top.index], top["mean"])
    ax[0].set(title="Avg first-innings score, top 15 venues", xlabel="runs")
    sns.lineplot(data=a, x="season", y="first_innings_total", hue="competition", marker="o", errorbar=None, ax=ax[1])
    ax[1].set(title="Avg first-innings score by season", ylabel="runs")
    ax[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, out / "eda_2_venue_and_season.png")

    # 3. Run rate by over: how scoring builds across the innings
    per_over = balls[balls["match_id"].isin(a["match_id"])].groupby(["match_id", "innings", "over"])["runs_total"].sum()
    per_over = per_over.reset_index().merge(m[["match_id", "competition"]], on="match_id")
    per_over["over"] += 1
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(data=per_over[per_over["innings"] == 1], x="over", y="runs_total", hue="competition",
                 marker="o", ax=ax)
    ax.set(title=f"{fmt}: runs per over, first innings", ylabel="runs in over")
    save(fig, out / "eda_3_run_rate_by_over.png")

    # 4. Toss decision over time, and does winning the toss help?
    b = b.assign(toss_winner_won=(b["toss_winner"] == b["winner"]).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    pd.crosstab(b["season"], b["toss_decision"], normalize="index").plot.bar(stacked=True, ax=ax[0])
    ax[0].set(title="Toss decision by season", ylabel="share")
    sns.barplot(data=b, x="toss_decision", y="toss_winner_won", hue="competition", ax=ax[1])
    ax[1].axhline(0.5, color="grey", linestyle="--")
    ax[1].set(title="Toss winner's win rate by decision", ylabel="win rate")
    save(fig, out / "eda_4_toss.png")

    # 5. Batting first vs chasing
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=b, x="competition", y="chasing_team_won", ax=ax)
    ax.axhline(0.5, color="grey", linestyle="--")
    ax.set(title="Share of matches won by the chasing team", ylabel="chasing win rate")
    save(fig, out / "eda_5_bat_first_vs_chase.png")

    # 6. Correlation of checkpoint features with the final score
    cols = ["runs_so_far", "wickets_lost", "current_run_rate", "runrate_projection", "runs_last_5_overs",
            "wickets_last_5_overs", "venue_avg_first_innings", "batting_team_form", "bowling_team_form",
            "final_score_inn1"]
    n = cp["checkpoint_over"].nunique()
    fig, axes = plt.subplots(1, n, figsize=(6.7 * n, 6))
    for ax, (over, g) in zip(axes, cp.groupby("checkpoint_over")):
        sns.heatmap(g[cols].corr(), annot=True, fmt=".2f", cmap="scoreboard_div", vmin=-1, vmax=1, ax=ax, cbar=False,
                    annot_kws={"size": 7})
        ax.set_title(f"Checkpoint: after over {over}")
    save(fig, out / "eda_6_correlation.png")

    # 7. Final score by wickets lost at over 10
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=cp[cp["checkpoint_over"] == 10], x="wickets_lost", y="final_score_inn1", ax=ax)
    ax.set(title="Final score by wickets lost after 10 overs", ylabel="final first-innings score")
    save(fig, out / "eda_7_score_by_wickets_at_10.png")

    print(f"===== {fmt} =====")
    print("Avg first-innings score:", a.groupby("competition")["first_innings_total"].mean().round(1).to_dict())
    print("Chasing team win rate:", b.groupby("competition")["chasing_team_won"].mean().round(3).to_dict())
    print("Toss winner win rate:", round(b["toss_winner_won"].mean(), 3))
    print("Field-first share by season:",
          b.groupby("season")["toss_decision"].apply(lambda s: round((s == "field").mean(), 2)).to_dict())
    print("Corr(runrate_projection, final) by checkpoint:",
          cp.groupby("checkpoint_over")[["runrate_projection", "final_score_inn1"]].corr().iloc[0::2, 1].round(3).to_dict())
    print(f"Saved 7 figures to {out}")


def main() -> None:
    m = pd.read_csv(PROCESSED_DIR / "matches_clean.csv")
    balls = pd.read_csv(PROCESSED_DIR / "balls.csv", usecols=["match_id", "innings", "over", "runs_total"])
    for fmt in FORMATS:
        eda_format(fmt, m[m["format"] == fmt], balls)


if __name__ == "__main__":
    main()
