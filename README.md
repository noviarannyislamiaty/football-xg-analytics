# Football Expected Goals (xG) Analytics

An end-to-end expected goals toolkit: a calibrated shot-quality model, a calibration
report (Brier, log loss, ECE, reliability curve), a player and team over/under-performance
report with significance tests, shot-map charts, a CLI and a FastAPI scoring endpoint.

> All data is **synthetic**. The league, clubs, players and client are **invented**.
> Nothing here describes a real competition, club or person.

## Client problem (fictional client)

*Tidewater Scouting Collective* is an invented analytics department working for clubs in
the invented **Coral Coast Premier League**. Their scouts judged strikers on raw goal
counts, which rewards lucky streaks and hides strikers who get into great positions but
finish badly. They asked for:

1. A probability for every shot ("how often does an average player score from here?").
2. Proof that the probabilities are **calibrated**, not only well ranked.
3. A season report saying which players and teams score more or fewer goals than their
   chances deserve, and whether that gap is bigger than chance alone would explain.
4. A way for the video team to score a single shot from a script or an internal web tool.

## Solution

| Piece | What it does |
|---|---|
| `xgmodel/data.py` | Seeded generator of 9,000 shots for 8 invented clubs (112 invented players). Goals come from a known logistic process **plus a hidden finishing skill per player**, so the report can be checked against ground truth. |
| `xgmodel/features.py` | Pitch geometry (distance to goal centre, angle subtended by the posts), one-hot body part / assist type / situation, input validation. |
| `xgmodel/model.py` | `XGModel` wrapper: logistic regression (scaled) or histogram gradient boosting; save/load. |
| `xgmodel/calibration.py` | Brier score, Brier skill score, log loss, ROC AUC, reliability table (quantile/uniform bins), expected calibration error. |
| `xgmodel/report.py` | Player/team goals vs xG, non-penalty splits, z-score and two-sided p-value (normal approximation to the Poisson-binomial), verdict. |
| `xgmodel/pipeline.py` | Match-grouped train/test split, model comparison, **out-of-fold** xG for the season report (no shot is scored by a model that saw its match), charts, Excel export. |
| `xgmodel/plots.py` | Half-pitch shot map, reliability curve, goals-minus-xG bars (matplotlib, headless). |
| `xgmodel/cli.py` | `generate`, `train`, `evaluate`, `score`, `demo` commands. |
| `xgmodel/api.py` | FastAPI app: `GET /health`, `POST /score`, `POST /score/batch` with pydantic validation. |

### Architecture

```
scripts/generate_data.py ──► data/shots.csv ──► features (distance, angle, one-hots)
                                                    │
                     match-grouped split ◄──────────┘
                     │                │
            train logistic / GBM   test set ──► calibration metrics + reliability curve
                     │
          best by test log loss ──► outputs/xg_model.pkl ──► CLI `score` / FastAPI `/score`
                     │
        5-fold GroupKFold (by match) out-of-fold xG
                     │
     player/team report (goals − xG, z, p) ──► CSV + Excel + PNG charts
```

Coordinates: metres on a 105 × 68 pitch, attacking towards x = 105, goal centre at
(105, 34), goal width 7.32 m.

## How to run

```bash
python3 -m pip install -r requirements.txt

python3 scripts/generate_data.py            # data/shots.csv (seed 42, reproducible byte-for-byte)
python3 -m xgmodel demo                     # full pipeline -> outputs/ and docs/
python3 -m xgmodel score --x 96 --y 30 --assist-type cutback
python3 -m xgmodel train --data data/shots.csv --model outputs/xg_model.pkl --algorithm gbm
python3 -m xgmodel evaluate --data data/shots.csv --model outputs/xg_model.pkl

XG_MODEL_PATH=outputs/xg_model.pkl uvicorn xgmodel.api:app --port 8000
curl -X POST localhost:8000/score -H 'content-type: application/json' \
     -d '{"x": 94, "y": 34, "situation": "penalty"}'

python3 -m pytest -q                        # 167 tests
```

## Measured demo results

Numbers below come from `python3 -m xgmodel demo` (seed 42) and are saved in
`outputs/metrics.json`. Test set = 2,284 shots from 60 held-out matches (25% of matches);
training = 6,716 shots.

| Model (test set) | Brier | Brier skill | Log loss | ECE | ROC AUC | Total xG vs 317 goals |
|---|---|---|---|---|---|---|
| Constant base rate | 0.1195 | 0.000 | 0.4028 | 0.003 | 0.500 | 323.1 |
| Gradient boosting | 0.1054 | 0.118 | 0.3636 | 0.027 | 0.737 | 321.9 |
| **Logistic (selected)** | **0.1040** | **0.130** | **0.3526** | **0.018** | **0.751** | **324.3** |
| Oracle (true generating probability) | 0.1035 | 0.134 | 0.3482 | 0.018 | 0.755 | 333.2 |

- The logistic model gets within 0.0044 log loss of the oracle that knows the true
  probabilities, and beats gradient boosting on this data (the generating process is
  close to logistic, so this is expected and worth saying to a client).
- Season-wide out-of-fold xG: **1,267.3 xG vs 1,267 goals** over 9,000 shots, ECE 0.006,
  AUC 0.781.
- **Skill recovery:** for the 76 players with 30+ shots, (goals − xG) per shot has a
  Spearman correlation of **0.66** (p = 1.1e-10) with the hidden finishing skill used to
  simulate them.
- **Flagged players:** 8 over-performers and 3 under-performers at |z| ≥ 1.96 out of 111
  players with shots. 10 of the 11 have a hidden skill of the matching sign; the one miss
  (Ilario Cobbleworth, 4 goals from 0.87 xG on 7 shots) is a small-sample streak.
  With 111 tests at 5%, about 5–6 false flags are expected by chance, so the report
  should be read as a shortlist for video review, not a verdict.
- **Team level:** Driftwood Borough scored 135 from 157.2 xG (z = −2.11), the only flagged
  team; it also has the lowest mean hidden finishing skill in the simulation (−0.13).
- CLI examples (`outputs/cli_score_examples.txt`): penalty 0.762 xG; cut-back shot from
  9.9 m 0.394; header from a cross at 6.7 m 0.173; unassisted shot from 27.7 m 0.033.

### Output files

- `outputs/metrics.json`, `outputs/demo_run_stdout.json`
- `outputs/player_report.csv`, `outputs/team_report.csv`, `outputs/xg_report.xlsx` (teams, players, calibration sheets)
- `outputs/shots_scored.csv` (every shot with out-of-fold xG)
- `outputs/reliability_logistic.csv`, `outputs/reliability_gbm.csv`
- Charts (also copied to `docs/`): `shot_map_test_set.png`, `shot_map_top_team.png`,
  `reliability_curve.png`, `player_goals_minus_xg.png`, `team_goals_minus_xg.png`
- `outputs/xg_model.pkl` (trained on all 9,000 shots)

![Shot map](docs/shot_map_test_set.png)
![Reliability curve](docs/reliability_curve.png)

## Tests

167 pytest tests cover geometry (penalty spot distance and angle, symmetry, bounds),
validation errors, generator determinism and realism checks, metric formulas (checked
against scikit-learn), reliability binning edge cases, model monotonicity (closer,
central, foot, cut-back raise xG), save/load, the report maths and verdicts, skill
recovery, every CLI command, every API route including validation errors (422) and a
missing model (503), the full pipeline and PNG output.

## Limits and what is not tested

- Synthetic data only. Real event data has freeze-frame (defender and keeper positions),
  shot height and pre-shot movement, which this model does not use; real-data accuracy
  is not claimed.
- The over/under-performance test uses a normal approximation and no multiple-testing
  correction (documented above).
- The API is tested in-process with FastAPI's `TestClient`; running it under uvicorn,
  authentication, rate limiting and deployment are not tested.
- No LLM is used, so no API keys are needed.
