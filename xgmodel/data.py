"""Seeded synthetic shot-event generator for a fictional league.

Every team, player and match is invented. Goal outcomes are drawn from a known
"true" logistic process plus a hidden per-player finishing skill, so that the
over/under-performance report has a ground truth to be checked against.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import (
    FIRST_NAMES,
    GOAL_Y,
    LAST_NAMES,
    PENALTY_SPOT_X,
    PITCH_LENGTH,
    PITCH_WIDTH,
    TEAMS,
)
from .features import shot_angle, shot_distance

SHOT_COLUMNS = [
    "shot_id", "match_id", "minute", "team", "player", "x", "y",
    "body_part", "assist_type", "situation", "distance", "angle",
    "true_xg", "is_goal",
]

BODY_EFFECT = {"right_foot": 0.0, "left_foot": -0.05, "head": -0.85, "other": -0.6}
ASSIST_EFFECT = {"none": 0.0, "through_ball": 0.55, "cross": -0.25, "cutback": 0.65,
                 "pass": 0.15, "set_piece": -0.15}
SITUATION_EFFECT = {"open_play": 0.0, "counter": 0.35, "corner": -0.2,
                    "free_kick": -0.35, "penalty": 0.0}
PENALTY_LOGIT = 1.15  # ~0.76 conversion


@dataclass(frozen=True)
class GeneratorConfig:
    n_shots: int = 9000
    players_per_team: int = 14
    n_matches: int = 240
    skill_sd: float = 0.30
    seed: int = 42


def make_roster(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Build an invented roster with unique names, a shot volume and a hidden skill."""
    rows = []
    used = set()
    for team in TEAMS:
        for i in range(cfg.players_per_team):
            while True:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if name not in used:
                    used.add(name)
                    break
            # forwards (first 4) shoot more often
            volume = rng.gamma(4.0 if i < 4 else 1.2, 1.0)
            rows.append({"team": team, "player": name, "volume": volume,
                         "finishing_skill": rng.normal(0.0, cfg.skill_sd)})
    return pd.DataFrame(rows)


def true_logit(distance, angle, body_part, assist_type, situation):
    distance = np.asarray(distance, float)
    angle = np.asarray(angle, float)
    base = -0.75 - 0.10 * distance + 1.1 * angle
    base = base + np.array([BODY_EFFECT[b] for b in body_part])
    base = base + np.array([ASSIST_EFFECT[a] for a in assist_type])
    base = base + np.array([SITUATION_EFFECT[s] for s in situation])
    pen = np.asarray(situation) == "penalty"
    return np.where(pen, PENALTY_LOGIT, base)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _sample_context(rng: np.random.Generator, n: int):
    situation = rng.choice(["open_play", "counter", "corner", "free_kick", "penalty"],
                           size=n, p=[0.70, 0.10, 0.11, 0.06, 0.03])
    body = np.empty(n, dtype=object)
    assist = np.empty(n, dtype=object)
    x = np.empty(n)
    y = np.empty(n)
    for i, s in enumerate(situation):
        if s == "penalty":
            x[i], y[i] = PENALTY_SPOT_X, GOAL_Y
            body[i] = rng.choice(["right_foot", "left_foot"], p=[0.75, 0.25])
            assist[i] = "none"
            continue
        if s == "free_kick":
            dist = rng.uniform(17, 32)
            theta = rng.uniform(-0.8, 0.8)
            body[i] = rng.choice(["right_foot", "left_foot"], p=[0.7, 0.3])
            assist[i] = "none"
        elif s == "corner":
            dist = abs(rng.normal(8.5, 3.5)) + 2.5
            theta = rng.normal(0, 0.45)
            body[i] = rng.choice(["head", "right_foot", "left_foot", "other"], p=[0.55, 0.25, 0.12, 0.08])
            assist[i] = rng.choice(["set_piece", "cross", "none"], p=[0.75, 0.15, 0.10])
        else:
            dist = rng.gamma(4.0, 4.2) + 3.0
            dist = min(dist, 38.0)
            theta = rng.normal(0, 0.55)
            body[i] = rng.choice(["right_foot", "left_foot", "head", "other"], p=[0.55, 0.27, 0.13, 0.05])
            if body[i] == "head":
                assist[i] = rng.choice(["cross", "set_piece", "pass"], p=[0.75, 0.1, 0.15])
            else:
                probs = [0.30, 0.12, 0.08, 0.12, 0.38, 0.0] if s == "open_play" else [0.2, 0.4, 0.05, 0.15, 0.2, 0.0]
                assist[i] = rng.choice(["none", "through_ball", "cross", "cutback", "pass", "set_piece"], p=probs)
        theta = float(np.clip(theta, -1.45, 1.45))
        x[i] = np.clip(PITCH_LENGTH - dist * np.cos(theta), 50.0, PITCH_LENGTH - 0.5)
        y[i] = np.clip(GOAL_Y + dist * np.sin(theta), 0.5, PITCH_WIDTH - 0.5)
    return x, y, body.astype(str), assist.astype(str), situation.astype(str)


def generate_shots(cfg: GeneratorConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (shots, roster). Fully determined by ``cfg.seed``."""
    cfg = cfg or GeneratorConfig()
    if cfg.n_shots <= 0:
        raise ValueError("n_shots must be positive")
    rng = np.random.default_rng(cfg.seed)
    roster = make_roster(cfg, rng)
    w = roster["volume"].to_numpy()
    idx = rng.choice(len(roster), size=cfg.n_shots, p=w / w.sum())
    x, y, body, assist, situation = _sample_context(rng, cfg.n_shots)
    dist = shot_distance(x, y)
    ang = shot_angle(x, y)
    logit = true_logit(dist, ang, body, assist, situation)
    skill = roster["finishing_skill"].to_numpy()[idx]
    p_true = _sigmoid(logit)                  # league-average chance quality
    p_actual = _sigmoid(logit + skill)        # what this shooter converts at
    is_goal = (rng.random(cfg.n_shots) < p_actual).astype(int)
    shots = pd.DataFrame({
        "shot_id": np.arange(1, cfg.n_shots + 1),
        "match_id": rng.integers(1, cfg.n_matches + 1, size=cfg.n_shots),
        "minute": rng.integers(1, 96, size=cfg.n_shots),
        "team": roster["team"].to_numpy()[idx],
        "player": roster["player"].to_numpy()[idx],
        "x": np.round(x, 2),
        "y": np.round(y, 2),
        "body_part": body,
        "assist_type": assist,
        "situation": situation,
        "distance": np.round(dist, 3),
        "angle": np.round(ang, 4),
        "true_xg": np.round(p_true, 4),
        "is_goal": is_goal,
    })
    return shots[SHOT_COLUMNS], roster


def train_test_split_by_match(shots: pd.DataFrame, test_frac: float = 0.25, seed: int = 7):
    """Split by match id so no match leaks between train and test."""
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be in (0, 1)")
    rng = np.random.default_rng(seed)
    matches = np.sort(shots["match_id"].unique())
    rng.shuffle(matches)
    n_test = max(1, int(round(len(matches) * test_frac)))
    test_ids = set(matches[:n_test].tolist())
    mask = shots["match_id"].isin(test_ids)
    return shots[~mask].reset_index(drop=True), shots[mask].reset_index(drop=True)
