"""Merge per-topology parallel result CSVs into results/tables/."""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLIT = os.path.join(ROOT, "results", "tables_split")
OUT = os.path.join(ROOT, "results", "tables")
TOPOS = ["AttMpls", "Cernet", "Cesnet1993", "Geant2012", "Ibm", "Internetmci"]
NAMES = ["e1_calibration", "e2_elicitation", "e3_transfer", "e4_minimal",
         "e5_coverage", "e6_attribution", "e7_ablation", "e8_cost",
         "e9_crossdefect", "e10_outoflib", "e11_fuzzablation", "e12_seeds"]


def main():
    missing = [t for t in TOPOS if not os.path.isdir(os.path.join(SPLIT, t))]
    if missing:
        raise SystemExit(f"missing topology outputs: {missing}")
    os.makedirs(OUT, exist_ok=True)
    for name in NAMES:
        frames = []
        for tp in TOPOS:
            p = os.path.join(SPLIT, tp, name + ".csv")
            if os.path.exists(p):
                frames.append(pd.read_csv(p))
            else:
                print(f"  note: {tp}/{name}.csv absent")
        if not frames:
            print(f"  skip {name}: no frames")
            continue
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        print(f"{name:18s} rows={len(df)}")
    print("merged into", OUT)


if __name__ == "__main__":
    main()
