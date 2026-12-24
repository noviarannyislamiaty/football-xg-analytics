"""Regenerate the synthetic dataset in data/ (seeded, reproducible).

Usage: python scripts/generate_data.py [--n-shots 9000] [--seed 42]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xgmodel.data import GeneratorConfig, generate_shots  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shots", type=int, default=9000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    shots, roster = generate_shots(GeneratorConfig(n_shots=a.n_shots, seed=a.seed))
    (ROOT / "data").mkdir(exist_ok=True)
    shots.to_csv(ROOT / "data" / "shots.csv", index=False)
    roster.drop(columns="volume").to_csv(ROOT / "data" / "roster_with_hidden_skill.csv", index=False)
    print(f"wrote {len(shots)} shots ({shots['is_goal'].sum()} goals) and {len(roster)} players to data/")
