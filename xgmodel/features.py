"""Geometry and feature engineering for shots."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import (
    ASSIST_TYPES,
    BODY_PARTS,
    GOAL_WIDTH,
    GOAL_X,
    GOAL_Y,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SITUATIONS,
)

__all__ = [
    "PITCH_LENGTH",
    "PITCH_WIDTH",
    "GOAL_WIDTH",
    "shot_distance",
    "shot_angle",
    "build_feature_frame",
    "FEATURE_COLUMNS",
    "validate_shots",
]

REQUIRED_COLUMNS = ("x", "y", "body_part", "assist_type", "situation")


def shot_distance(x, y):
    """Euclidean distance (m) from shot location to the centre of the goal."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.hypot(GOAL_X - x, GOAL_Y - y)


def shot_angle(x, y):
    """Angle (radians) subtended by the goal mouth at the shot location.

    Uses the law of cosines between the two posts. Value is in [0, pi].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = GOAL_X - x
    y1 = GOAL_Y - GOAL_WIDTH / 2.0
    y2 = GOAL_Y + GOAL_WIDTH / 2.0
    a1 = np.arctan2(y2 - y, dx)
    a2 = np.arctan2(y1 - y, dx)
    ang = np.abs(a1 - a2)
    return np.clip(ang, 0.0, np.pi)


def validate_shots(df: pd.DataFrame) -> None:
    """Raise ValueError if a shot frame is missing columns or has invalid values."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if df[["x", "y"]].isna().any().any():
        raise ValueError("x/y contain missing values")
    if ((df["x"] < 0) | (df["x"] > PITCH_LENGTH)).any():
        raise ValueError("x must be within [0, 105]")
    if ((df["y"] < 0) | (df["y"] > PITCH_WIDTH)).any():
        raise ValueError("y must be within [0, 68]")
    for col, vocab in (("body_part", BODY_PARTS), ("assist_type", ASSIST_TYPES), ("situation", SITUATIONS)):
        bad = set(df[col].unique()) - set(vocab)
        if bad:
            raise ValueError(f"unknown {col} values: {sorted(bad)}")


def _one_hot(series: pd.Series, vocab, prefix: str) -> pd.DataFrame:
    cat = pd.Categorical(series, categories=list(vocab))
    out = pd.get_dummies(cat, prefix=prefix, dtype=float)
    out.index = series.index
    return out


NUMERIC_COLUMNS = ["distance", "angle", "log_distance", "dist_x_angle", "header_distance"]
FEATURE_COLUMNS = (
    NUMERIC_COLUMNS
    + [f"body_{b}" for b in BODY_PARTS]
    + [f"assist_{a}" for a in ASSIST_TYPES]
    + [f"sit_{s}" for s in SITUATIONS]
)


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw shots into a numeric model matrix with a fixed column order."""
    validate_shots(df)
    dist = shot_distance(df["x"], df["y"])
    ang = shot_angle(df["x"], df["y"])
    is_head = (df["body_part"] == "head").to_numpy(dtype=float)
    num = pd.DataFrame(
        {
            "distance": dist,
            "angle": ang,
            "log_distance": np.log1p(dist),
            "dist_x_angle": dist * ang,
            "header_distance": dist * is_head,
        },
        index=df.index,
    )
    parts = [
        num,
        _one_hot(df["body_part"], BODY_PARTS, "body"),
        _one_hot(df["assist_type"], ASSIST_TYPES, "assist"),
        _one_hot(df["situation"], SITUATIONS, "sit"),
    ]
    out = pd.concat(parts, axis=1)
    return out[FEATURE_COLUMNS]
