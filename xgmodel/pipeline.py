"""End-to-end demo: generate -> train -> calibrate -> report -> charts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .calibration import evaluate, reliability_table
from .data import GeneratorConfig, generate_shots, train_test_split_by_match
from .model import XGModel
from .plots import performance_bar, reliability_plot, shot_map
from .report import player_report, skill_recovery, team_report


def out_of_fold_xg(shots: pd.DataFrame, algorithm: str = "logistic", n_splits: int = 5,
                   seed: int = 0) -> np.ndarray:
    """xG for every shot from a model that never saw that shot's match."""
    oof = np.zeros(len(shots))
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(shots, groups=shots["match_id"]):
        m = XGModel(algorithm, seed=seed).fit(shots.iloc[tr])
        oof[te] = m.predict_xg(shots.iloc[te])
    return oof


def _round(d: dict, nd: int = 4) -> dict:
    return {k: (float(f"{v:.3e}") if k == "p_value" else round(v, nd)) if isinstance(v, float) else v
            for k, v in d.items()}


def run_pipeline(out_dir="outputs", data_dir="data", n_shots: int = 9000, seed: int = 42,
                 docs_dir=None) -> dict:
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    shots, roster = generate_shots(GeneratorConfig(n_shots=n_shots, seed=seed))
    shots.to_csv(data_dir / "shots.csv", index=False)
    roster.drop(columns="volume").to_csv(data_dir / "roster_with_hidden_skill.csv", index=False)

    train, test = train_test_split_by_match(shots, test_frac=0.25, seed=seed)
    metrics = {"n_train": len(train), "n_test": len(test), "models": {}}
    tables = {}
    models = {}
    for algo in ("logistic", "gbm"):
        m = XGModel(algo, seed=seed).fit(train)
        p = m.predict_xg(test)
        metrics["models"][algo] = _round(evaluate(test["is_goal"], p))
        tables[algo] = reliability_table(test["is_goal"], p, n_bins=10)
        tables[algo].to_csv(out_dir / f"reliability_{algo}.csv", index=False)
        models[algo] = m
    base = np.full(len(test), train["is_goal"].mean())
    metrics["models"]["baseline_constant"] = _round(evaluate(test["is_goal"], base))
    metrics["models"]["oracle_true_xg"] = _round(evaluate(test["is_goal"], test["true_xg"].to_numpy()))

    best = min(("logistic", "gbm"), key=lambda a: metrics["models"][a]["log_loss"])
    metrics["selected_model"] = best
    final = XGModel(best, seed=seed).fit(shots)
    final.save(out_dir / "xg_model.pkl")

    oof = out_of_fold_xg(shots, best, seed=seed)
    scored = shots.assign(xg=np.round(oof, 4))
    scored.to_csv(out_dir / "shots_scored.csv", index=False)
    preport = player_report(shots, oof, min_shots=1)
    treport = team_report(shots, oof)
    preport.to_csv(out_dir / "player_report.csv", index=False)
    treport.to_csv(out_dir / "team_report.csv", index=False)
    with pd.ExcelWriter(out_dir / "xg_report.xlsx") as xw:
        treport.to_excel(xw, sheet_name="teams", index=False)
        preport.to_excel(xw, sheet_name="players", index=False)
        pd.DataFrame([{"model": k, **v} for k, v in metrics["models"].items()]).to_excel(
            xw, sheet_name="calibration", index=False)

    metrics["skill_recovery"] = _round(skill_recovery(preport, roster, min_shots=30))
    metrics["oof_selected_model"] = _round(evaluate(shots["is_goal"], oof))
    metrics["players_flagged"] = {
        "over": int((preport["verdict"] == "over-performing").sum()),
        "under": int((preport["verdict"] == "under-performing").sum()),
        "total": int(len(preport)),
    }
    if best == "logistic":
        metrics["logistic_coefficients"] = _round(final.coefficients().to_dict())

    charts = []
    top_team = treport.iloc[0]["team"]
    charts.append(shot_map(test, models[best].predict_xg(test), out_dir / "shot_map_test_set.png",
                           title="Test-set shots, Coral Coast Premier League (fictional)"))
    tm = shots[shots["team"] == top_team]
    charts.append(shot_map(tm, oof[tm.index], out_dir / "shot_map_top_team.png",
                           title=f"{top_team}: season shot map"))
    charts.append(reliability_plot(tables, out_dir / "reliability_curve.png"))
    charts.append(performance_bar(preport[preport["shots"] >= 30], out_dir / "player_goals_minus_xg.png",
                                  title="Players (30+ shots): goals minus xG"))
    charts.append(performance_bar(treport, out_dir / "team_goals_minus_xg.png", label_col="team",
                                  top_n=20, title="Teams: goals minus xG"))
    metrics["charts"] = [str(c.name) for c in charts]

    with (out_dir / "metrics.json").open("w") as fh:
        json.dump(metrics, fh, indent=2)
    if docs_dir is not None:
        docs_dir = Path(docs_dir)
        docs_dir.mkdir(parents=True, exist_ok=True)
        for c in charts:
            (docs_dir / c.name).write_bytes(Path(c).read_bytes())
    return metrics
