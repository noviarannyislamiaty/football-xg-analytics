import numpy as np
import pandas as pd
import pytest

from xgmodel.calibration import evaluate
from xgmodel.model import XGModel


def one(**kw):
    base = {"x": 94.0, "y": 34.0, "body_part": "right_foot", "assist_type": "none", "situation": "open_play"}
    base.update(kw)
    return pd.DataFrame([base])


def test_unknown_algorithm():
    with pytest.raises(ValueError):
        XGModel("deep_magic")


def test_unfitted_predict_raises():
    with pytest.raises(RuntimeError):
        XGModel().predict_xg(one())


def test_unfitted_save_raises(tmp_path):
    with pytest.raises(RuntimeError):
        XGModel().save(tmp_path / "x.pkl")


def test_fit_requires_label(shots):
    with pytest.raises(ValueError):
        XGModel().fit(shots.drop(columns="is_goal"))


def test_fit_requires_both_classes(shots):
    with pytest.raises(ValueError):
        XGModel().fit(shots.assign(is_goal=0))


def test_fit_records_metadata(logistic_model, split):
    assert logistic_model.n_train_ == len(split[0])
    assert 0 < logistic_model.train_goal_rate_ < 1


@pytest.mark.parametrize("fixture", ["logistic_model", "gbm_model"])
def test_predictions_are_probabilities(request, fixture, split):
    p = request.getfixturevalue(fixture).predict_xg(split[1])
    assert p.shape == (len(split[1]),) and (p >= 0).all() and (p <= 1).all()


@pytest.mark.parametrize("fixture", ["logistic_model", "gbm_model"])
def test_beats_constant_baseline(request, fixture, split):
    train, test = split
    p = request.getfixturevalue(fixture).predict_xg(test)
    model_ll = evaluate(test["is_goal"], p)["log_loss"]
    base_ll = evaluate(test["is_goal"], np.full(len(test), train["is_goal"].mean()))["log_loss"]
    assert model_ll < base_ll


@pytest.mark.parametrize("fixture", ["logistic_model", "gbm_model"])
def test_auc_reasonable(request, fixture, split):
    p = request.getfixturevalue(fixture).predict_xg(split[1])
    assert evaluate(split[1]["is_goal"], p)["roc_auc"] > 0.7


def test_logistic_well_calibrated(logistic_model, split):
    p = logistic_model.predict_xg(split[1])
    assert evaluate(split[1]["is_goal"], p)["ece"] < 0.05


def test_total_xg_close_to_goals(logistic_model, split):
    p = logistic_model.predict_xg(split[1])
    goals = split[1]["is_goal"].sum()
    assert abs(p.sum() - goals) / goals < 0.15


def test_close_to_true_xg(logistic_model, split):
    p = logistic_model.predict_xg(split[1])
    assert np.corrcoef(p, split[1]["true_xg"])[0, 1] > 0.9


def test_closer_shot_higher_xg(logistic_model):
    assert logistic_model.predict_xg(one(x=99))[0] > logistic_model.predict_xg(one(x=80))[0]


def test_central_higher_than_wide(logistic_model):
    assert logistic_model.predict_xg(one(x=95, y=34))[0] > logistic_model.predict_xg(one(x=95, y=12))[0]


def test_header_lower_than_foot(logistic_model):
    assert logistic_model.predict_xg(one(body_part="head", x=97))[0] < logistic_model.predict_xg(one(x=97))[0]


def test_penalty_xg_in_expected_range(logistic_model):
    assert 0.6 < logistic_model.predict_xg(one(situation="penalty"))[0] < 0.9


def test_cutback_better_than_cross(logistic_model):
    a = logistic_model.predict_xg(one(x=96, assist_type="cutback"))[0]
    b = logistic_model.predict_xg(one(x=96, assist_type="cross"))[0]
    assert a > b


def test_coefficients_distance_negative(logistic_model):
    c = logistic_model.coefficients()
    assert c["distance"] < 0 and len(c) == 20


def test_coefficients_not_for_gbm(gbm_model):
    with pytest.raises(RuntimeError):
        gbm_model.coefficients()


def test_save_load_roundtrip(model_path, logistic_model, split):
    loaded = XGModel.load(model_path)
    np.testing.assert_allclose(loaded.predict_xg(split[1]), logistic_model.predict_xg(split[1]))


def test_load_rejects_foreign_pickle(tmp_path):
    import pickle
    f = tmp_path / "bad.pkl"
    f.write_bytes(pickle.dumps([1, 2, 3]))
    with pytest.raises(ValueError):
        XGModel.load(f)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        XGModel.load(tmp_path / "none.pkl")


def test_gbm_deterministic(split):
    a = XGModel("gbm", seed=3).fit(split[0]).predict_xg(split[1])
    b = XGModel("gbm", seed=3).fit(split[0]).predict_xg(split[1])
    np.testing.assert_allclose(a, b)
