"""Player and team xG vs goals over/under-performance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)
    out = g.agg(shots=("is_goal", "size"), goals=("is_goal", "sum"), xg=("xg", "sum"),
                var=("xg", lambda s: float(np.sum(s * (1 - s)))),
                non_penalty_goals=("npg", "sum"), non_penalty_xg=("npxg", "sum")).reset_index()
    out["goals_minus_xg"] = out["goals"] - out["xg"]
    out["xg_per_shot"] = out["xg"] / out["shots"]
    out["conversion"] = out["goals"] / out["shots"]
    sd = np.sqrt(out["var"].clip(lower=1e-12))
    out["z_score"] = out["goals_minus_xg"] / sd
    # Two-sided Poisson-binomial normal approximation
    out["p_value"] = 2 * stats.norm.sf(out["z_score"].abs())
    out["verdict"] = np.select(
        [(out["z_score"] >= 1.96), (out["z_score"] <= -1.96)],
        ["over-performing", "under-performing"], default="in line with xG",
    )
    return out.drop(columns="var").sort_values("goals_minus_xg", ascending=False).reset_index(drop=True)


def _prep(shots: pd.DataFrame, xg) -> pd.DataFrame:
    xg = np.asarray(xg, dtype=float)
    if len(xg) != len(shots):
        raise ValueError("xg length must match number of shots")
    df = shots[["team", "player", "situation", "is_goal"]].copy()
    df["xg"] = xg
    pen = df["situation"] == "penalty"
    df["npg"] = np.where(pen, 0, df["is_goal"])
    df["npxg"] = np.where(pen, 0.0, df["xg"])
    return df


def player_report(shots: pd.DataFrame, xg, min_shots: int = 1) -> pd.DataFrame:
    df = _prep(shots, xg)
    rep = _summarise(df, ["player", "team"])
    return rep[rep["shots"] >= min_shots].reset_index(drop=True)


def team_report(shots: pd.DataFrame, xg) -> pd.DataFrame:
    return _summarise(_prep(shots, xg), ["team"])


def skill_recovery(player_rep: pd.DataFrame, roster: pd.DataFrame, min_shots: int = 30) -> dict:
    """Spearman correlation between (goals - xG)/shot and the hidden finishing skill."""
    m = player_rep.merge(roster[["player", "finishing_skill"]], on="player")
    m = m[m["shots"] >= min_shots]
    if len(m) < 3:
        return {"n_players": int(len(m)), "spearman": float("nan"), "p_value": float("nan")}
    rho, pv = stats.spearmanr(m["goals_minus_xg"] / m["shots"], m["finishing_skill"])
    return {"n_players": int(len(m)), "spearman": float(rho), "p_value": float(pv)}
