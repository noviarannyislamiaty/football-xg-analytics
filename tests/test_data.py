import numpy as np
import pandas as pd
import pytest

from xgmodel.constants import ASSIST_TYPES, BODY_PARTS, SITUATIONS, TEAMS
from xgmodel.data import (SHOT_COLUMNS, GeneratorConfig, generate_shots, true_logit,
                          train_test_split_by_match)
from xgmodel.features import shot_distance


def test_columns(shots):
    assert list(shots.columns) == SHOT_COLUMNS


def test_row_count(shots):
    assert len(shots) == 4000


def test_deterministic_with_seed():
    a, _ = generate_shots(GeneratorConfig(n_shots=500, seed=5))
    b, _ = generate_shots(GeneratorConfig(n_shots=500, seed=5))
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a, _ = generate_shots(GeneratorConfig(n_shots=500, seed=5))
    b, _ = generate_shots(GeneratorConfig(n_shots=500, seed=6))
    assert not a.equals(b)


def test_invalid_n_shots():
    with pytest.raises(ValueError):
        generate_shots(GeneratorConfig(n_shots=0))


def test_shot_ids_unique(shots):
    assert shots["shot_id"].is_unique


def test_coordinates_within_pitch(shots):
    assert shots["x"].between(0, 105).all() and shots["y"].between(0, 68).all()


def test_categories_within_vocab(shots):
    assert set(shots["body_part"]) <= set(BODY_PARTS)
    assert set(shots["assist_type"]) <= set(ASSIST_TYPES)
    assert set(shots["situation"]) <= set(SITUATIONS)


def test_all_situations_present(shots):
    assert set(shots["situation"]) == set(SITUATIONS)


def test_penalties_from_spot(shots):
    pen = shots[shots["situation"] == "penalty"]
    assert (pen["x"] == 94.0).all() and (pen["y"] == 34.0).all()


def test_penalties_taken_with_foot(shots):
    pen = shots[shots["situation"] == "penalty"]
    assert set(pen["body_part"]) <= {"right_foot", "left_foot"}


def test_free_kicks_are_direct_and_long(shots):
    fk = shots[shots["situation"] == "free_kick"]
    assert (fk["assist_type"] == "none").all() and (fk["distance"] > 15).all()


def test_headers_rarely_unassisted(shots):
    heads = shots[(shots["body_part"] == "head") & (shots["situation"] == "open_play")]
    assert (heads["assist_type"] != "none").all()


def test_goal_rate_realistic(shots):
    assert 0.08 < shots["is_goal"].mean() < 0.20


def test_penalty_conversion_realistic(shots):
    pen = shots[shots["situation"] == "penalty"]
    assert 0.6 < pen["is_goal"].mean() < 0.9


def test_headers_convert_less_than_feet(shots):
    g = shots.groupby(shots["body_part"] == "head")["is_goal"].mean()
    assert g[True] < g[False]


def test_close_shots_convert_more(shots):
    close = shots[shots["distance"] < 10]["is_goal"].mean()
    far = shots[shots["distance"] > 25]["is_goal"].mean()
    assert close > 3 * far


def test_true_xg_is_probability(shots):
    assert shots["true_xg"].between(0, 1).all()


def test_distance_column_consistent(shots):
    assert np.allclose(shots["distance"], shot_distance(shots["x"], shots["y"]), atol=0.01)


def test_teams_are_fictional_list(shots):
    assert set(shots["team"]) <= set(TEAMS)


def test_roster_unique_names(roster):
    assert roster["player"].is_unique


def test_roster_size(roster):
    assert len(roster) == len(TEAMS) * 14


def test_roster_has_hidden_skill(roster):
    assert "finishing_skill" in roster and abs(roster["finishing_skill"].mean()) < 0.15


def test_true_logit_penalty_constant():
    z = true_logit([30, 5], [0.1, 1.0], ["head", "right_foot"], ["cross", "none"], ["penalty", "penalty"])
    assert z[0] == z[1]


def test_true_logit_head_lower_than_foot():
    z = true_logit([10, 10], [0.5, 0.5], ["head", "right_foot"], ["none", "none"], ["open_play"] * 2)
    assert z[0] < z[1]


def test_split_no_match_leak(split):
    train, test = split
    assert set(train["match_id"]).isdisjoint(set(test["match_id"]))


def test_split_covers_all(shots, split):
    assert len(split[0]) + len(split[1]) == len(shots)


def test_split_fraction_approx(shots, split):
    assert 0.15 < len(split[1]) / len(shots) < 0.35


@pytest.mark.parametrize("frac", [0, 1, -0.1, 1.5])
def test_split_invalid_fraction(shots, frac):
    with pytest.raises(ValueError):
        train_test_split_by_match(shots, test_frac=frac)
