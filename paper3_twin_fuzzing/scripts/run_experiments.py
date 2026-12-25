"""Run the experiment suite of the twin-based defect elicitation study."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from experiments import run_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--budget", type=int, default=2880)
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    run_all(out_dir=args.out, iters=args.iters, episodes=args.episodes,
            budget=args.budget, suffix=args.suffix)
