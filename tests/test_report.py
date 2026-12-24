import numpy as np
import pandas as pd
import pytest

from xgmodel.report import player_report, skill_recovery, team_report


def toy():
    return pd.DataFrame({
        "team": ["A", "A", "A", "B", "B"],
        "player": ["p1", "p1", "p2", "p3", "p3"],
        "situation": ["open_play", "penalty", "open_play", "open_play", "open_play"],
        "is_goal": [1, 1, 0, 0, 0],
    })


XG = np.array([0.2, 0.76, 0.1, 0.3, 0.4])


def test_team_totals():
    t = team_report(toy(), XG).set_index("team")
    assert t.loc["A", "goals"] == 2 and t.loc["A", "xg"] == pytest.approx(1.06)
    assert t.loc["B", "shots"] == 2


def test_team_goals_minus_xg():
    t = team_report(toy(), XG).set_index("team")
    assert t.loc["A", "goals_minus_xg"] == pytest.approx(0.94)


def test_non_penalty_excludes_penalties():
    t = team_report(toy(), XG).set_index("team")
    assert t.loc["A", "non_penalty_goals"] == 1 and t.loc["A", "non_penalty_xg"] == pytest.approx(0.3)


def test_player_report_keys():
    p = player_report(toy(), XG)
    assert {"player", "team", "shots", "goals", "xg", "z_score", "p_value", "verdict"} <= set(p.columns)


def test_sorted_by_overperformance():
    p = player_report(toy(), XG)
    assert p["goals_minus_xg"].is_monotonic_decreasing


def test_min_shots_filter():
    p = player_report(toy(), XG, min_shots=2)
    assert set(p["player"]) == {"p1", "p3"}


def test_xg_length_mismatch():
    with pytest.raises(ValueError):
        team_report(toy(), XG[:3])


def test_conversion_and_xg_per_shot():
    p = player_report(toy(), XG).set_index("player")
    assert p.loc["p3", "conversion"] == 0 and p.loc["p3", "xg_per_shot"] == pytest.approx(0.35)


def test_z_score_sign():
    p = player_report(toy(), XG).set_index("player")
    assert p.loc["p1", "z_score"] > 0 and p.loc["p3", "z_score"] < 0


def test_verdict_overperformer_flagged():
    df = pd.DataFrame({"team": ["T"] * 100, "player": ["hot"] * 100,
                       "situation": ["open_play"] * 100, "is_goal": [1] * 30 + [0] * 70})
    p = player_report(df, np.full(100, 0.1))
    assert p["verdict"].iloc[0] == "over-performing" and p["p_value"].iloc[0] < 0.05


def test_verdict_underperformer_flagged():
    df = pd.DataFrame({"team": ["T"] * 100, "player": ["cold"] * 100,
                       "situation": ["open_play"] * 100, "is_goal": [0] * 100})
    assert player_report(df, np.full(100, 0.15))["verdict"].iloc[0] == "under-performing"


def test_verdict_neutral():
    df = pd.DataFrame({"team": ["T"] * 50, "player": ["avg"] * 50,
                       "situation": ["open_play"] * 50, "is_goal": [1] * 5 + [0] * 45})
    assert player_report(df, np.full(50, 0.1))["verdict"].iloc[0] == "in line with xG"


def test_report_sums_match_shots(shots):
    xg = shots["true_xg"].to_numpy()
    t = team_report(shots, xg)
    assert t["shots"].sum() == len(shots) and t["goals"].sum() == shots["is_goal"].sum()
    assert t["xg"].sum() == pytest.approx(xg.sum())


def test_skill_recovery_positive(shots, roster):
    rep = player_report(shots, shots["true_xg"].to_numpy())
    res = skill_recovery(rep, roster, min_shots=30)
    assert res["n_players"] > 10 and res["spearman"] > 0.3


def test_skill_recovery_too_few_players(shots, roster):
    rep = player_report(shots, shots["true_xg"].to_numpy())
    res = skill_recovery(rep, roster, min_shots=10_000)
    assert res["n_players"] == 0 and np.isnan(res["spearman"])
