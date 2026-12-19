"""Run the experiment suite (E1-E9, including E1r and the multi-seed E7/E8/E9) of the
protocol-inversion study."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import experiments as E   # noqa: E402

FUNCS = {"e1": E.e1, "e2": E.e2, "e3": E.e3, "e4": E.e4, "e5": E.e5, "e6": E.e6,
         "e7": E.e7, "e7b": E.e7b, "e1rep": E.e1_rep, "e8": E.e8, "e8full": E.e8full, "e9": E.e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma separated subset, e.g. e1,e2")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(FUNCS)
    for n in names:
        print("== running", n, flush=True)
        if args.quick:
            if n == "e1":
                E.e1(n_seeds=1, out_name="e1_quick")
            elif n == "e5":
                E.e5(reps=2)
            else:
                FUNCS[n]()
        else:
            FUNCS[n]()
        print("== done", n, flush=True)


if __name__ == "__main__":
    main()
