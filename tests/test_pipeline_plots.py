import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from xgmodel.calibration import reliability_table
from xgmodel.pipeline import out_of_fold_xg, run_pipeline
from xgmodel.plots import performance_bar, reliability_plot, shot_map
from xgmodel.report import team_report


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    m = run_pipeline(root / "out", root / "data", n_shots=2500, seed=9, docs_dir=root / "docs")
    return root, m


def test_pipeline_files(pipeline_run):
    root, _ = pipeline_run
    for f in ["metrics.json", "player_report.csv", "team_report.csv", "xg_report.xlsx",
              "xg_model.pkl", "shots_scored.csv", "reliability_logistic.csv", "reliability_gbm.csv",
              "shot_map_test_set.png", "reliability_curve.png"]:
        assert (root / "out" / f).exists(), f
    assert (root / "data" / "shots.csv").exists()


def test_pipeline_docs_copied(pipeline_run):
    root, m = pipeline_run
    for c in m["charts"]:
        assert (root / "docs" / c).exists()


def test_pipeline_metrics_json_matches(pipeline_run):
    root, m = pipeline_run
    assert json.loads((root / "out" / "metrics.json").read_text())["selected_model"] == m["selected_model"]


def test_pipeline_models_beat_baseline(pipeline_run):
    _, m = pipeline_run
    base = m["models"]["baseline_constant"]["log_loss"]
    assert m["models"]["logistic"]["log_loss"] < base and m["models"]["gbm"]["log_loss"] < base


def test_pipeline_selected_is_best(pipeline_run):
    _, m = pipeline_run
    sel = m["selected_model"]
    other = "gbm" if sel == "logistic" else "logistic"
    assert m["models"][sel]["log_loss"] <= m["models"][other]["log_loss"]


def test_pipeline_oracle_bounds(pipeline_run):
    _, m = pipeline_run
    assert m["models"]["oracle_true_xg"]["log_loss"] < m["models"]["baseline_constant"]["log_loss"]


def test_excel_sheets(pipeline_run):
    root, _ = pipeline_run
    xl = pd.ExcelFile(root / "out" / "xg_report.xlsx")
    assert set(xl.sheet_names) == {"teams", "players", "calibration"}


def test_scored_csv_has_xg(pipeline_run):
    root, _ = pipeline_run
    df = pd.read_csv(root / "out" / "shots_scored.csv")
    assert "xg" in df and df["xg"].between(0, 1).all()


def test_pipeline_flag_counts(pipeline_run):
    _, m = pipeline_run
    f = m["players_flagged"]
    assert f["over"] + f["under"] <= f["total"]


def test_oof_no_nan_and_length(shots):
    oof = out_of_fold_xg(shots.iloc[:1500], n_splits=3)
    assert len(oof) == 1500 and np.isfinite(oof).all() and (oof > 0).all()


def _is_png(path):
    with Image.open(path) as im:
        return im.format == "PNG" and im.size[0] > 300 and im.size[1] > 300


def test_shot_map_png(tmp_path, shots):
    p = shot_map(shots.iloc[:300], shots["true_xg"].iloc[:300], tmp_path / "a" / "map.png")
    assert _is_png(p)


def test_reliability_png(tmp_path, shots):
    t = reliability_table(shots["is_goal"], shots["true_xg"])
    assert _is_png(reliability_plot({"truth": t}, tmp_path / "rel.png"))


def test_performance_bar_png(tmp_path, shots):
    rep = team_report(shots, shots["true_xg"].to_numpy())
    assert _is_png(performance_bar(rep, tmp_path / "bar.png", label_col="team"))
