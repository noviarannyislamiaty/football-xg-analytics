import math
import json

import pandas as pd
import pytest

from xgmodel.cli import build_parser, main
from xgmodel.scoring import score_shot


def test_score_shot_fields(logistic_model):
    r = score_shot(logistic_model, 94, 34)
    assert set(r) == {"xg", "distance_m", "angle_deg", "inputs"}
    assert r["distance_m"] == 11.0 and 0 < r["xg"] < 1


def test_score_shot_angle_degrees(logistic_model):
    assert score_shot(logistic_model, 94, 34)["angle_deg"] == pytest.approx(2 * math.degrees(math.atan(3.66 / 11)), abs=0.01)


def test_score_shot_rejects_bad_category(logistic_model):
    with pytest.raises(ValueError):
        score_shot(logistic_model, 94, 34, body_part="tail")


def test_score_shot_rejects_off_pitch(logistic_model):
    with pytest.raises(ValueError):
        score_shot(logistic_model, 120, 34)


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_cli_generate(tmp_path, capsys):
    out = tmp_path / "s.csv"
    assert main(["generate", "--out", str(out), "--n-shots", "300", "--seed", "1"]) == 0
    df = pd.read_csv(out)
    assert len(df) == 300
    assert json.loads(capsys.readouterr().out)["rows"] == 300


def test_cli_train_evaluate_score(tmp_path, capsys):
    data, model = tmp_path / "s.csv", tmp_path / "m.pkl"
    main(["generate", "--out", str(data), "--n-shots", "1500"])
    assert main(["train", "--data", str(data), "--model", str(model)]) == 0
    assert model.exists()
    capsys.readouterr()
    assert main(["evaluate", "--data", str(data), "--model", str(model)]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert ev["n_shots"] == 1500 and 0 < ev["brier"] < 0.2
    assert main(["score", "--model", str(model), "--x", "99", "--y", "34", "--body-part", "head"]) == 0
    sc = json.loads(capsys.readouterr().out)
    assert 0 < sc["xg"] < 1 and sc["inputs"]["body_part"] == "head"


def test_cli_train_gbm(tmp_path, capsys):
    data, model = tmp_path / "s.csv", tmp_path / "g.pkl"
    main(["generate", "--out", str(data), "--n-shots", "1200"])
    assert main(["train", "--data", str(data), "--model", str(model), "--algorithm", "gbm"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["algorithm"] == "gbm"


def test_cli_missing_model_returns_error(tmp_path, capsys):
    assert main(["score", "--model", str(tmp_path / "nope.pkl"), "--x", "90", "--y", "34"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_invalid_choice():
    with pytest.raises(SystemExit):
        main(["score", "--x", "90", "--y", "34", "--situation", "throw_in"])


def test_cli_score_off_pitch_returns_error(model_path, capsys):
    assert main(["score", "--model", str(model_path), "--x", "200", "--y", "34"]) == 2
