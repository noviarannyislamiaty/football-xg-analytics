"""Matplotlib charts: shot map and reliability curve (headless Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Rectangle  # noqa: E402

from .constants import GOAL_WIDTH, GOAL_Y, PITCH_LENGTH, PITCH_WIDTH  # noqa: E402

GOAL_COLOR = "#d1495b"
MISS_COLOR = "#2e86ab"


def _draw_half_pitch(ax):
    lc = "#555555"
    ax.set_facecolor("#f4f6f1")
    ax.plot([52.5, 52.5], [0, PITCH_WIDTH], color=lc, lw=1)
    ax.plot([52.5, PITCH_LENGTH, PITCH_LENGTH, 52.5, 52.5], [0, 0, PITCH_WIDTH, PITCH_WIDTH, 0], color=lc, lw=1)
    ax.add_patch(Rectangle((PITCH_LENGTH - 16.5, GOAL_Y - 20.16), 16.5, 40.32, fill=False, ec=lc, lw=1))
    ax.add_patch(Rectangle((PITCH_LENGTH - 5.5, GOAL_Y - 9.16), 5.5, 18.32, fill=False, ec=lc, lw=1))
    ax.add_patch(Rectangle((PITCH_LENGTH, GOAL_Y - GOAL_WIDTH / 2), 1.2, GOAL_WIDTH, fill=False, ec=lc, lw=1.5))
    ax.plot(PITCH_LENGTH - 11, GOAL_Y, "o", color=lc, ms=2)
    ax.add_patch(Arc((PITCH_LENGTH - 11, GOAL_Y), 18.3, 18.3, theta1=127, theta2=233, ec=lc, lw=1))
    ax.add_patch(Arc((52.5, GOAL_Y), 18.3, 18.3, theta1=-90, theta2=90, ec=lc, lw=1))
    ax.set_xlim(51, PITCH_LENGTH + 2.5)
    ax.set_ylim(-1, PITCH_WIDTH + 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def shot_map(shots, xg, path, title: str = "Shot map") -> Path:
    """Scatter shots on a half pitch; marker area ~ xG, red = goal."""
    xg = np.asarray(xg, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 7.2), dpi=120)
    _draw_half_pitch(ax)
    goal = shots["is_goal"].to_numpy() == 1
    sizes = 15 + 450 * xg
    ax.scatter(shots["x"][~goal], shots["y"][~goal], s=sizes[~goal], c=MISS_COLOR, alpha=0.35,
               edgecolors="white", linewidths=0.4, label=f"No goal ({(~goal).sum()})")
    ax.scatter(shots["x"][goal], shots["y"][goal], s=sizes[goal], c=GOAL_COLOR, alpha=0.85,
               edgecolors="black", linewidths=0.5, label=f"Goal ({goal.sum()})")
    ax.set_title(f"{title}\n{len(shots)} shots, {goal.sum()} goals, {xg.sum():.1f} xG", fontsize=11)
    ax.legend(loc="lower left", fontsize=8, frameon=False, markerscale=0.6)
    fig.text(0.5, 0.02, "Marker area proportional to xG. Synthetic data, fictional league.",
             ha="center", fontsize=7, color="#666666")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def reliability_plot(tables: dict, path, title: str = "Reliability curve (test set)") -> Path:
    """Plot one or more reliability tables (name -> DataFrame)."""
    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    lim = 0.0
    colors = ["#2e86ab", "#d1495b", "#3b8b5a", "#7a5195"]
    for (name, tab), c in zip(tables.items(), colors):
        ax.plot(tab["mean_predicted"], tab["observed_rate"], "o-", color=c, label=name, ms=4)
        lim = max(lim, tab["mean_predicted"].max(), tab["observed_rate"].max())
    lim = min(1.0, lim * 1.08 + 0.02)
    ax.plot([0, lim], [0, lim], "--", color="#888888", lw=1, label="Perfect calibration")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted xG per bin")
    ax.set_ylabel("Observed goal rate per bin")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def performance_bar(report, path, top_n: int = 12, label_col: str = "player",
                    title: str = "Goals minus xG") -> Path:
    rep = report.sort_values("goals_minus_xg")
    if len(rep) > top_n:
        half = top_n // 2
        rep = rep.iloc[list(range(half)) + list(range(len(rep) - half, len(rep)))]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(rep) + 1.4), dpi=120)
    colors = [GOAL_COLOR if v > 0 else MISS_COLOR for v in rep["goals_minus_xg"]]
    ax.barh(rep[label_col], rep["goals_minus_xg"], color=colors)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set_xlabel("Goals - xG")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
