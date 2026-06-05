"""
Pair instruments to brackets using the ALREADY-EXTRACTED STEP files.
Reuses results_<tray>/brackets/*.stp and instruments/*.stp (positions are
preserved by STEPControl_AsIs), so we skip re-loading the giant tray STEP.

    python run_pairing_only.py --base-dir results_tray11
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from OCC.Core.STEPControl import STEPControl_Reader


def load_solids(folder):
    """Return list of {seq_no, name, shape} from <folder>/*.stp (named NNNN_name.stp)."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*.stp"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.match(r"(\d+)_(.*)", stem)
        seq = int(m.group(1)) if m else len(out)
        name = m.group(2) if m else stem
        reader = STEPControl_Reader()
        if reader.ReadFile(path) != 1:
            print(f"  ! read failed: {path}")
            continue
        reader.TransferRoots()
        shape = reader.OneShape()
        if shape.IsNull():
            print(f"  ! null shape: {path}")
            continue
        out.append({"seq_no": seq, "name": name, "shape": shape})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="results_tray11")
    ap.add_argument("--contact-tol", type=float, default=1.0)
    ap.add_argument("--score-threshold", type=float, default=0.5)
    ap.add_argument("--exact-k", type=int, default=6)
    args = ap.parse_args()

    brackets = load_solids(os.path.join(args.base_dir, "brackets"))
    instruments = load_solids(os.path.join(args.base_dir, "instruments"))
    print(f"Loaded {len(brackets)} brackets, {len(instruments)} instruments from {args.base_dir}")

    df_shapes = pd.DataFrame(brackets + instruments)
    bracket_seq = [b["seq_no"] for b in brackets]
    instr_seq = [i["seq_no"] for i in instruments]

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pairing"))
    from pair_instruments_brackets import pair_brackets_to_instruments, best_bracket_per_instrument

    print("Pairing (bbox prefilter + exact contact on shortlist)...")
    df_pairs = pair_brackets_to_instruments(
        df_shapes, bracket_seq, instr_seq,
        contact_tol=args.contact_tol, score_threshold=args.score_threshold,
        exact_k=args.exact_k, verbose=True)

    pairs_csv = os.path.join(args.base_dir, "instrument_bracket_pairs.csv")
    df_pairs.to_csv(pairs_csv, index=False)
    best = best_bracket_per_instrument(df_pairs)
    best.to_csv(os.path.join(args.base_dir, "best_bracket_per_instrument.csv"), index=False)

    print(f"\nDONE. {len(df_pairs)} candidate pairs across "
          f"{df_pairs['instrument_seq'].nunique() if not df_pairs.empty else 0} instruments.")
    print(f"  -> {pairs_csv}")
    if not df_pairs.empty:
        print("\nTop pairs by score:")
        print(df_pairs.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
