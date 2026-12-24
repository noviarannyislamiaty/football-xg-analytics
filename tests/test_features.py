import math

import numpy as np
import pandas as pd
import pytest

from xgmodel.constants import GOAL_WIDTH, GOAL_Y, PITCH_LENGTH
from xgmodel.features import (FEATURE_COLUMNS, build_feature_frame, shot_angle,
                              shot_distance, validate_shots)


def shot(**kw):
    base = {"x": 94.0, "y": 34.0, "body_part": "right_foot", "assist_type": "none", "situation": "open_play"}
    base.update(kw)
    return pd.DataFrame([base])


def test_distance_penalty_spot_is_11m():
    assert shot_distance(94.0, 34.0) == pytest.approx(11.0)


def test_distance_zero_at_goal_centre():
    assert shot_distance(PITCH_LENGTH, GOAL_Y) == pytest.approx(0.0)


def test_distance_pythagoras():
    assert shot_distance(PITCH_LENGTH - 3, GOAL_Y + 4) == pytest.approx(5.0)


def test_distance_vectorised():
    d = shot_distance([94, 84], [34, 34])
    assert np.allclose(d, [11, 21])


def test_distance_symmetric_in_y():
    assert shot_distance(90, 30) == pytest.approx(shot_distance(90, 38))


def test_angle_penalty_spot():
    expected = 2 * math.atan((GOAL_WIDTH / 2) / 11.0)
    assert shot_angle(94.0, 34.0) == pytest.approx(expected)


def test_angle_decreases_with_distance():
    assert shot_angle(100, 34) > shot_angle(90, 34) > shot_angle(70, 34)


def test_angle_smaller_from_wide_position():
    assert shot_angle(95, 34) > shot_angle(95, 10)


def test_angle_symmetric():
    assert shot_angle(95, 20) == pytest.approx(shot_angle(95, 48))


def test_angle_on_goal_line_between_posts_is_pi():
    assert shot_angle(PITCH_LENGTH, GOAL_Y) == pytest.approx(math.pi)


def test_angle_on_goal_line_outside_posts_is_zero():
    assert shot_angle(PITCH_LENGTH, 5.0) == pytest.approx(0.0, abs=1e-9)


def test_angle_bounded():
    xs = np.random.default_rng(0).uniform(0, 105, 500)
    ys = np.random.default_rng(1).uniform(0, 68, 500)
    a = shot_angle(xs, ys)
    assert (a >= 0).all() and (a <= math.pi).all()


def test_feature_columns_order_fixed():
    f = build_feature_frame(shot())
    assert list(f.columns) == FEATURE_COLUMNS


def test_feature_onehot_exactly_one_per_group():
    f = build_feature_frame(shot(body_part="head", assist_type="cross", situation="corner"))
    for prefix in ("body_", "assist_", "sit_"):
        cols = [c for c in FEATURE_COLUMNS if c.startswith(prefix)]
        assert f[cols].sum(axis=1).iloc[0] == 1.0


def test_feature_onehot_values():
    f = build_feature_frame(shot(body_part="head", assist_type="cross", situation="corner"))
    assert f["body_head"].iloc[0] == 1 and f["assist_cross"].iloc[0] == 1 and f["sit_corner"].iloc[0] == 1


def test_header_distance_zero_for_foot():
    assert build_feature_frame(shot())["header_distance"].iloc[0] == 0


def test_header_distance_equals_distance_for_head():
    f = build_feature_frame(shot(body_part="head"))
    assert f["header_distance"].iloc[0] == pytest.approx(f["distance"].iloc[0])


def test_log_distance():
    f = build_feature_frame(shot())
    assert f["log_distance"].iloc[0] == pytest.approx(math.log1p(11.0))


def test_feature_frame_preserves_index():
    df = pd.concat([shot(), shot(x=80)]).set_axis([10, 20])
    assert list(build_feature_frame(df).index) == [10, 20]


def test_feature_frame_all_numeric_no_nan(shots):
    f = build_feature_frame(shots)
    assert f.notna().all().all() and all(np.issubdtype(t, np.number) for t in f.dtypes)


def test_validate_missing_column():
    with pytest.raises(ValueError, match="missing"):
        validate_shots(shot().drop(columns="situation"))


@pytest.mark.parametrize("col,val", [("body_part", "knee"), ("assist_type", "telepathy"), ("situation", "throw_in")])
def test_validate_unknown_category(col, val):
    with pytest.raises(ValueError, match="unknown"):
        validate_shots(shot(**{col: val}))


@pytest.mark.parametrize("x,y", [(-1, 34), (106, 34), (90, -0.1), (90, 70)])
def test_validate_out_of_pitch(x, y):
    with pytest.raises(ValueError):
        validate_shots(shot(x=x, y=y))


def test_validate_nan():
    with pytest.raises(ValueError, match="missing"):
        validate_shots(shot(x=float("nan")))
