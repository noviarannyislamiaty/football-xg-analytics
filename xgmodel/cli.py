"""Command-line interface: ``python -m xgmodel <command>``."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .calibration import evaluate
from .constants import ASSIST_TYPES, BODY_PARTS, SITUATIONS
from .data import GeneratorConfig, generate_shots
from .model import ALGORITHMS, XGModel
from .scoring import score_shot


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xgmodel", description="Expected goals toolkit (fictional league)")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write a synthetic shot CSV")
    g.add_argument("--out", default="data/shots.csv")
    g.add_argument("--n-shots", type=int, default=9000)
    g.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train", help="train a model from a shot CSV")
    t.add_argument("--data", default="data/shots.csv")
    t.add_argument("--model", default="outputs/xg_model.pkl")
    t.add_argument("--algorithm", choices=ALGORITHMS, default="logistic")

    e = sub.add_parser("evaluate", help="calibration metrics of a model on a CSV")
    e.add_argument("--data", default="data/shots.csv")
    e.add_argument("--model", default="outputs/xg_model.pkl")

    s = sub.add_parser("score", help="score one shot")
    s.add_argument("--model", default="outputs/xg_model.pkl")
    s.add_argument("--x", type=float, required=True)
    s.add_argument("--y", type=float, required=True)
    s.add_argument("--body-part", choices=BODY_PARTS, default="right_foot")
    s.add_argument("--assist-type", choices=ASSIST_TYPES, default="none")
    s.add_argument("--situation", choices=SITUATIONS, default="open_play")

    d = sub.add_parser("demo", help="run the full pipeline and write outputs")
    d.add_argument("--out-dir", default="outputs")
    d.add_argument("--data-dir", default="data")
    d.add_argument("--docs-dir", default="docs")
    d.add_argument("--n-shots", type=int, default=9000)
    d.add_argument("--seed", type=int, default=42)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            shots, _ = generate_shots(GeneratorConfig(n_shots=args.n_shots, seed=args.seed))
            from pathlib import Path
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            shots.to_csv(args.out, index=False)
            print(json.dumps({"rows": len(shots), "goals": int(shots["is_goal"].sum()), "out": args.out}))
        elif args.command == "train":
            shots = pd.read_csv(args.data)
            m = XGModel(args.algorithm).fit(shots)
            m.save(args.model)
            print(json.dumps({"algorithm": args.algorithm, "n_train": m.n_train_, "model": args.model}))
        elif args.command == "evaluate":
            shots = pd.read_csv(args.data)
            m = XGModel.load(args.model)
            res = evaluate(shots["is_goal"], m.predict_xg(shots))
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}))
        elif args.command == "score":
            m = XGModel.load(args.model)
            print(json.dumps(score_shot(m, args.x, args.y, args.body_part, args.assist_type, args.situation)))
        elif args.command == "demo":
            from .pipeline import run_pipeline
            res = run_pipeline(args.out_dir, args.data_dir, n_shots=args.n_shots, seed=args.seed,
                               docs_dir=args.docs_dir)
            print(json.dumps(res, indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
