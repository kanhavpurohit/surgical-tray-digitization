"""
Headless Tray extraction + instrument<->bracket pairing pipeline.

Faithfully reproduces the v8_for_tray11.ipynb logic WITHOUT the interactive
ipywidgets / PyVista parts, so it runs start-to-finish unattended:

  load STEP -> rotate 90deg about X -> measure volume+bbox -> filter noise
  -> slice by volume rank to separate BRACKETS -> remainder = INSTRUMENTS
  -> save each as STEP -> spatially pair instruments to brackets.

Run inside the `stryker_env` conda env (needs pythonocc-core, pandas, numpy):

    python run_tray_pipeline.py \
        --input "Tray#11_Reverse Express Tray_AD.stp" \
        --base-dir results_tray11 \
        --rank 2 --threshold1 10 --threshold2 5 --min-volume 221

Outputs under --base-dir:
    solid_volume_xyz_lengths_<tray>.csv
    brackets/*.stp          instruments/*.stp
    instrument_bracket_pairs.csv     best_bracket_per_instrument.csv
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

import pandas as pd

from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Extend.DataExchange import read_step_file_with_names_colors
from OCC.Core.BRepGProp import brepgprop_VolumeProperties
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.gp import gp_Trsf, gp_Ax1, gp_Dir, gp_Pnt
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform


EXCLUDE_TERMS = ("generic tray", "latch", "logo", "c96ri1cpoignee01", "c96bn1apoignee01")
EXCLUDE_PREFIXES = ("000",)


# --------------------------------------------------------------------------- #
def load_and_rotate(input_filename: str):
    """Load STEP, rotate every solid 90deg about X, return named shapes_list."""
    print(f"Loading: {input_filename}")
    shapes_and_metadata = read_step_file_with_names_colors(input_filename)
    print(f"  shapes in file: {len(shapes_and_metadata)}")

    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), math.pi / 2)

    shapes_list = []
    seq_no = 0
    for shape, metadata in shapes_and_metadata.items():
        rotated = BRepBuilderAPI_Transform(shape, trsf).Shape()
        name = metadata[0] if isinstance(metadata, list) and metadata and metadata[0] else "unnamed"
        if name == "unnamed":
            continue
        shapes_list.append({
            "seq_no": seq_no,
            "shape": rotated,
            "shape_type": type(rotated).__name__,
            "name": name,
            "color": metadata[1] if isinstance(metadata, list) and len(metadata) > 1 else None,
        })
        seq_no += 1
    print(f"  named solids: {len(shapes_list)}")
    return shapes_list


def measure(df_shapes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df_shapes.iterrows():
        shp = r["shape"]
        try:
            props = GProp_GProps()
            brepgprop_VolumeProperties(shp, props)
            vol = props.Mass()
            box = Bnd_Box()
            brepbndlib_Add(shp, box)
            xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
            rows.append({"seq_no": r["seq_no"], "name": r["name"], "volume": vol,
                         "x_length": xmax - xmin, "y_length": ymax - ymin, "z_length": zmax - zmin})
        except Exception:
            rows.append({"seq_no": r["seq_no"], "name": r["name"], "volume": None,
                         "x_length": None, "y_length": None, "z_length": None})
    return pd.DataFrame(rows)


def filter_records(df_shapes, volume_by_seq, min_volume, top_n):
    """Reproduce the notebook's noise/volume filtering. Returns (viz_records, selected_seq_nos)."""
    recs = df_shapes.to_dict(orient="records")

    def name_ok(r):
        nl = str(r.get("name", "")).lower()
        if any(t in nl for t in EXCLUDE_TERMS):
            return False
        if any(nl.startswith(p) for p in EXCLUDE_PREFIXES):
            return False
        return True

    recs = [r for r in recs if name_ok(r)]

    eligible = []
    for r in recs:
        v = volume_by_seq.get(r["seq_no"])
        if v is None or pd.isna(v):
            continue
        if abs(v) < min_volume:
            continue
        eligible.append(r)

    # exclude the top_n largest volumes (tray body etc.)
    eligible_sorted = sorted(eligible, key=lambda r: abs(volume_by_seq[r["seq_no"]]))
    exclude = set()
    if top_n > 0:
        exclude.update(r["seq_no"] for r in eligible_sorted[-top_n:])

    viz_records = [r for r in eligible if r["seq_no"] not in exclude]
    selected_seq_nos = [r["seq_no"] for r in viz_records]
    print(f"  filtered solids kept (selected): {len(selected_seq_nos)} "
          f"(min_volume={min_volume}, dropped top {top_n} by volume)")
    return viz_records, selected_seq_nos


def slice_brackets(rank, selected_seq_nos, shapes_list, df_shapes, volume_by_seq, threshold1, threshold2):
    """Solids crossing a Z-plane just above the rank-N largest solids = brackets."""
    dfa = df_shapes[["seq_no", "name", "shape"]].copy()
    dfa["volume"] = dfa["seq_no"].map(volume_by_seq)
    dfa = dfa[dfa["volume"].notna()].sort_values("volume", ascending=False)
    if len(dfa) < rank:
        raise RuntimeError(f"Need >= {rank} solids with volume, found {len(dfa)}")

    z_slices = []
    for cur in range(1, rank + 1):
        target = dfa.iloc[cur - 1]
        box = Bnd_Box()
        brepbndlib_Add(target["shape"], box)
        _, _, tzmin, _, _, _ = box.Get()
        thr = threshold1 if cur == 1 else threshold2
        z_slices.append(tzmin + thr)
        print(f"  rank{cur}: '{target['name']}' vol={target['volume']:.1f} -> slice z={tzmin+thr:.2f}")

    sel = set(selected_seq_nos)
    hits = set()
    for rec in shapes_list:
        if rec["seq_no"] not in sel:
            continue
        box = Bnd_Box()
        brepbndlib_Add(rec["shape"], box)
        _, _, zmin_i, _, _, zmax_i = box.Get()
        if any(zmin_i <= z <= zmax_i for z in z_slices):
            hits.add(rec["seq_no"])
    print(f"  bracket solids (crossing slice planes): {len(hits)}")
    return hits


def save_steps(seq_nos, seq_to_shape_name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for seq in sorted(seq_nos):
        if seq not in seq_to_shape_name:
            continue
        shp, name = seq_to_shape_name[seq]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or f"solid_{seq}"
        writer = STEPControl_Writer()
        writer.Transfer(shp, STEPControl_AsIs)
        if writer.Write(os.path.join(out_dir, f"{seq:04d}_{safe}.stp")) == IFSelect_RetDone:
            saved += 1
    print(f"  saved {saved} STEP files -> {out_dir}")
    return saved


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to tray STEP/.stp file")
    ap.add_argument("--base-dir", default="results_tray11")
    ap.add_argument("--min-volume", type=float, default=221.0)
    ap.add_argument("--rank", type=int, default=2, help="how many tray layers to slice")
    ap.add_argument("--threshold1", type=float, default=10.0, help="Z offset for rank-1 slice (mm)")
    ap.add_argument("--threshold2", type=float, default=5.0, help="Z offset for rank-2+ slices (mm)")
    ap.add_argument("--top-n", type=int, default=3, help="drop N largest solids (tray body)")
    ap.add_argument("--contact-tol", type=float, default=1.0, help="pairing: mm distance counted as touching")
    ap.add_argument("--score-threshold", type=float, default=0.5, help="pairing: min score to accept a pair")
    args = ap.parse_args()

    base_dir = args.base_dir
    os.makedirs(base_dir, exist_ok=True)
    tray_safe = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(args.input))[0])

    # 1. load + rotate
    shapes_list = load_and_rotate(args.input)
    df_shapes = pd.DataFrame(shapes_list)

    # 2. measure
    print("Measuring volume + bounding boxes...")
    df_metrics = measure(df_shapes)
    df_metrics.to_csv(os.path.join(base_dir, f"solid_volume_xyz_lengths_{tray_safe}.csv"), index=False)
    volume_by_seq = dict(zip(df_metrics["seq_no"], df_metrics["volume"]))

    # 3. filter
    print("Filtering noise / tray body...")
    viz_records, selected_seq_nos = filter_records(df_shapes, volume_by_seq, args.min_volume, args.top_n)
    seq_to_shape_name = {int(r["seq_no"]): (r["shape"], str(r["name"])) for r in viz_records}

    # 4. slice -> brackets ; remainder -> instruments
    print("Slicing to separate brackets...")
    bracket_seq = slice_brackets(args.rank, selected_seq_nos, shapes_list, df_shapes,
                                 volume_by_seq, args.threshold1, args.threshold2)
    instrument_seq = set(int(s) for s in selected_seq_nos) - set(int(s) for s in bracket_seq)
    print(f"Brackets: {len(bracket_seq)} | Instruments: {len(instrument_seq)}")

    # 5. save
    save_steps(bracket_seq, seq_to_shape_name, os.path.join(base_dir, "brackets"))
    save_steps(instrument_seq, seq_to_shape_name, os.path.join(base_dir, "instruments"))

    # 6. pair (import the pairing module shipped alongside)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pairing"))
    from pair_instruments_brackets import pair_brackets_to_instruments, best_bracket_per_instrument
    print("Pairing instruments to brackets (exact contact + overlap)...")
    df_pairs = pair_brackets_to_instruments(
        df_shapes, bracket_seq, instrument_seq,
        contact_tol=args.contact_tol, score_threshold=args.score_threshold)
    pairs_csv = os.path.join(base_dir, "instrument_bracket_pairs.csv")
    df_pairs.to_csv(pairs_csv, index=False)
    best_bracket_per_instrument(df_pairs).to_csv(
        os.path.join(base_dir, "best_bracket_per_instrument.csv"), index=False)
    print(f"  wrote {len(df_pairs)} candidate pairs -> {pairs_csv}")
    print("\nDONE. Inspect brackets/ + instruments/ STEP files in CAD to verify pairs.")


if __name__ == "__main__":
    main()
