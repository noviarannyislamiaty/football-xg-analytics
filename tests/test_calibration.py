import numpy as np
import pytest

from xgmodel.calibration import (brier_score, brier_skill_score, evaluate,
                                 expected_calibration_error, log_loss, reliability_table)


def test_brier_perfect():
    assert brier_score([0, 1, 1], [0, 1, 1]) == 0


def test_brier_worst():
    assert brier_score([0, 1], [1, 0]) == 1


def test_brier_known_value():
    assert brier_score([1, 0], [0.8, 0.4]) == pytest.approx((0.04 + 0.16) / 2)


def test_log_loss_known_value():
    assert log_loss([1, 0], [0.8, 0.4]) == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)


def test_log_loss_clipped_finite():
    assert np.isfinite(log_loss([1, 0], [0.0, 1.0]))


def test_log_loss_matches_sklearn():
    from sklearn.metrics import log_loss as sk
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0.01, 0.99, 200)
    assert log_loss(y, p) == pytest.approx(sk(y, p))


def test_brier_matches_sklearn():
    from sklearn.metrics import brier_score_loss
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0, 1, 200)
    assert brier_score(y, p) == pytest.approx(brier_score_loss(y, p))


def test_brier_skill_climatology_zero():
    y = np.array([0, 0, 1, 0])
    assert brier_skill_score(y, np.full(4, 0.25)) == pytest.approx(0.0)


def test_brier_skill_perfect_one():
    assert brier_skill_score([0, 1, 0], [0, 1, 0]) == pytest.approx(1.0)


def test_brier_skill_all_same_label():
    assert brier_skill_score([0, 0], [0.1, 0.2]) == 0.0


@pytest.mark.parametrize("y,p", [([0, 1], [0.5]), ([], []), ([0, 2], [0.1, 0.2]), ([0, 1], [-0.1, 0.5]), ([0, 1], [0.2, 1.2])])
def test_invalid_inputs(y, p):
    with pytest.raises(ValueError):
        brier_score(y, p)


def test_reliability_counts_sum():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 1000)
    y = (rng.random(1000) < p).astype(int)
    t = reliability_table(y, p, n_bins=10)
    assert t["count"].sum() == 1000


def test_reliability_uniform_bins():
    p = np.linspace(0.05, 0.95, 10)
    t = reliability_table(np.zeros(10), p, n_bins=10, strategy="uniform")
    assert len(t) == 10 and (t["count"] == 1).all()


def test_reliability_quantile_balanced():
    p = np.random.default_rng(3).uniform(0, 1, 1000)
    t = reliability_table(np.zeros(1000), p, n_bins=5)
    assert t["count"].min() >= 190


def test_reliability_constant_prediction_single_bin():
    t = reliability_table([0, 1, 0, 0], [0.25] * 4, n_bins=10)
    assert len(t) == 1 and t["observed_rate"].iloc[0] == 0.25


def test_reliability_handles_p_equal_one():
    t = reliability_table([1, 0], [1.0, 0.0], n_bins=4, strategy="uniform")
    assert t["count"].sum() == 2


def test_reliability_bad_strategy():
    with pytest.raises(ValueError):
        reliability_table([0, 1], [0.1, 0.9], strategy="magic")


def test_reliability_bad_bins():
    with pytest.raises(ValueError):
        reliability_table([0, 1], [0.1, 0.9], n_bins=0)


def test_ece_small_for_calibrated_sample():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02


def test_ece_large_for_miscalibrated():
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 1, 5000)
    y = (rng.random(5000) < p).astype(int)
    assert expected_calibration_error(y, np.clip(p * 0.3, 0, 1)) > 0.2


def test_evaluate_keys_and_totals():
    r = evaluate([0, 1, 0, 1], [0.2, 0.7, 0.1, 0.6])
    assert set(r) >= {"brier", "log_loss", "ece", "roc_auc", "total_xg", "goals", "n_shots"}
    assert r["goals"] == 2 and r["total_xg"] == pytest.approx(1.6)


def test_evaluate_auc_nan_single_class():
    assert np.isnan(evaluate([0, 0], [0.1, 0.2])["roc_auc"])
