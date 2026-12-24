"""Score a single shot (used by both the CLI and the API)."""
from __future__ import annotations

import pandas as pd

from .constants import ASSIST_TYPES, BODY_PARTS, SITUATIONS
from .features import shot_angle, shot_distance, validate_shots


def score_shot(model, x: float, y: float, body_part: str = "right_foot",
               assist_type: str = "none", situation: str = "open_play") -> dict:
    frame = pd.DataFrame([{"x": float(x), "y": float(y), "body_part": body_part,
                           "assist_type": assist_type, "situation": situation}])
    validate_shots(frame)
    xg = float(model.predict_xg(frame)[0])
    return {
        "xg": round(xg, 4),
        "distance_m": round(float(shot_distance(x, y)), 2),
        "angle_deg": round(float(shot_angle(x, y)) * 180.0 / 3.141592653589793, 2),
        "inputs": {"x": float(x), "y": float(y), "body_part": body_part,
                   "assist_type": assist_type, "situation": situation},
    }


VOCAB = {"body_part": BODY_PARTS, "assist_type": ASSIST_TYPES, "situation": SITUATIONS}
