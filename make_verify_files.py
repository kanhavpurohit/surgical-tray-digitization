"""
Build per-instrument STEP files for manual CAD verification of the pairing.

For each instrument in instrument_bracket_pairs.csv, writes ONE STEP file
containing the instrument solid + its predicted bracket(s), positions intact.
Open it in FreeCAD/Creo: if they nest/touch, the pairing is correct.

    python make_verify_files.py --base-dir results_tray11
Outputs -> results_tray11/verify/<instr_seq>_<instr_name>__<n>brackets.stp
"""
from __future__ import annotations
import argparse, glob, os, re, warnings
warnings.filterwarnings("ignore")

import pandas as pd
from OCC.Core.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IFSelect import IFSelect_RetDone


def index_folder(folder):
    idx = {}
    for path in glob.glob(os.path.join(folder, "*.stp")):
        m = re.match(r"(\d+)_", os.path.basename(path))
        if m:
            idx[int(m.group(1))] = path
    return idx


def read_shape(path):
    r = STEPControl_Reader()
    if r.ReadFile(path) != 1:
        return None
    r.TransferRoots()
    s = r.OneShape()
    return None if s.IsNull() else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="results_tray11")
    ap.add_argument("--only-strong", action="store_true",
                    help="only include bracket pairs with min_distance <= 1mm")
    args = ap.parse_args()

    pairs = pd.read_csv(os.path.join(args.base_dir, "instrument_bracket_pairs.csv"))
    if args.only_strong:
        pairs = pairs[pairs["min_distance_mm"] <= 1.0]

    instr_idx = index_folder(os.path.join(args.base_dir, "instruments"))
    brack_idx = index_folder(os.path.join(args.base_dir, "brackets"))
    out_dir = os.path.join(args.base_dir, "verify")
    os.makedirs(out_dir, exist_ok=True)

    written = 0
    for i_seq, grp in pairs.groupby("instrument_seq"):
        i_path = instr_idx.get(int(i_seq))
        if not i_path:
            continue
        i_shape = read_shape(i_path)
        if i_shape is None:
            continue

        writer = STEPControl_Writer()
        writer.Transfer(i_shape, STEPControl_AsIs)
        nb = 0
        for b_seq in grp["bracket_seq"]:
            b_path = brack_idx.get(int(b_seq))
            if not b_path:
                continue
            b_shape = read_shape(b_path)
            if b_shape is not None:
                writer.Transfer(b_shape, STEPControl_AsIs)
                nb += 1

        i_name = re.sub(r"[^A-Za-z0-9._-]+", "_",
                        str(grp["instrument_name"].iloc[0]))[:50]
        out = os.path.join(out_dir, f"{int(i_seq):04d}_{i_name}__{nb}brackets.stp")
        if writer.Write(out) == IFSelect_RetDone:
            written += 1

    print(f"Wrote {written} verification STEP files -> {out_dir}")
    print("Open any in FreeCAD/Creo: instrument + its predicted bracket(s) together.")


if __name__ == "__main__":
    main()
