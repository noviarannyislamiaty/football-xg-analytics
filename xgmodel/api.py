"""FastAPI service that scores shots with a trained xG model.

Run: ``XG_MODEL_PATH=outputs/xg_model.pkl uvicorn xgmodel.api:app``
"""
from __future__ import annotations

import os
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .constants import PITCH_LENGTH, PITCH_WIDTH
from .model import XGModel
from .scoring import score_shot

BodyPart = Literal["right_foot", "left_foot", "head", "other"]
Assist = Literal["none", "through_ball", "cross", "cutback", "pass", "set_piece"]
Situation = Literal["open_play", "counter", "corner", "free_kick", "penalty"]


class ShotIn(BaseModel):
    x: float = Field(..., ge=0, le=PITCH_LENGTH, description="metres from own goal line (goal at 105)")
    y: float = Field(..., ge=0, le=PITCH_WIDTH, description="metres from the bottom touchline")
    body_part: BodyPart = "right_foot"
    assist_type: Assist = "none"
    situation: Situation = "open_play"


class ShotOut(BaseModel):
    xg: float
    distance_m: float
    angle_deg: float


class BatchIn(BaseModel):
    shots: List[ShotIn] = Field(..., min_length=1, max_length=1000)


class BatchOut(BaseModel):
    results: List[ShotOut]
    total_xg: float


def create_app(model: XGModel | None = None, model_path: str | None = None) -> FastAPI:
    app = FastAPI(title="xG scoring API (fictional league demo)", version=__version__)
    state = {"model": model}

    def get_model() -> XGModel:
        if state["model"] is None:
            path = model_path or os.environ.get("XG_MODEL_PATH", "outputs/xg_model.pkl")
            try:
                state["model"] = XGModel.load(path)
            except FileNotFoundError:
                raise HTTPException(status_code=503, detail=f"model file not found: {path}")
        return state["model"]

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "model_loaded": state["model"] is not None}

    @app.post("/score", response_model=ShotOut)
    def score(shot: ShotIn):
        r = score_shot(get_model(), **shot.model_dump())
        return ShotOut(xg=r["xg"], distance_m=r["distance_m"], angle_deg=r["angle_deg"])

    @app.post("/score/batch", response_model=BatchOut)
    def score_batch(batch: BatchIn):
        m = get_model()
        res = [score_shot(m, **s.model_dump()) for s in batch.shots]
        outs = [ShotOut(xg=r["xg"], distance_m=r["distance_m"], angle_deg=r["angle_deg"]) for r in res]
        return BatchOut(results=outs, total_xg=round(sum(o.xg for o in outs), 4))

    return app


app = create_app()
