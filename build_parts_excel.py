"""
Build the single Excel deliverable: one row per part with
  - category : instrument / bracket / ignored
  - dimensions : volume + X/Y/Z bounding-box lengths
  - material : silicone / metal / PP / ... derived from the CAD color

Material is inferred from each solid's STEP color (Quantity_Color RGB), because
the tray CAD is colour-coded by material. Edit COLOR_TO_MATERIAL below once the
real colour->material legend is known (run once first to see the colours).

Run in stryker_env:
    python build_parts_excel.py --input "<tray>.stp" --base-dir results_tray7 --out tray7_parts.xlsx
"""
from __future__ import annotations
import argparse, os, sys, warnings
warnings.filterwarnings("ignore")

import pandas as pd

# reuse the extraction logic already written
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tray_pipeline import load_and_rotate, measure, filter_records, slice_brackets

from OCC.Core.BRepGProp import brepgprop_SurfaceProperties
from OCC.Core.GProp import GProp_GProps


def surface_area(shape):
    try:
        p = GProp_GProps()
        brepgprop_SurfaceProperties(shape, p)
        return p.Mass()  # for surface props, Mass() returns total area
    except Exception:
        return None


def eff_thickness(volume, area):
    """Average wall thickness proxy: t = 2V/A (thin-shell approximation)."""
    if not volume or not area or area <= 0:
        return None
    return 2.0 * abs(volume) / area


# ---- colour -> material legend (CALIBRATE after first run) -------------------
# keys are "R,G,B" rounded to 2 decimals (each 0..1). Fill in once colours seen.
COLOR_TO_MATERIAL = {
    # "0.59,0.64,0.85": "metal",
    # "0.90,0.90,0.90": "PP",
    # "0.20,0.20,0.20": "silicone",
}
DEFAULT_MATERIAL = "UNKNOWN"


def color_rgb(c):
    if c is None:
        return (None, None, None)
    try:
        return (round(c.Red(), 3), round(c.Green(), 3), round(c.Blue(), 3))
    except Exception:
        return (None, None, None)


def rgb_hex(r, g, b):
    if r is None:
        return ""
    return "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))


def material_from_color(r, g, b):
    if r is None:
        return DEFAULT_MATERIAL
    key = f"{round(r,2)},{round(g,2)},{round(b,2)}"
    return COLOR_TO_MATERIAL.get(key, DEFAULT_MATERIAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base-dir", default="results_parts")
    ap.add_argument("--out", default="parts.xlsx")
    ap.add_argument("--min-volume", type=float, default=221.0)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--threshold1", type=float, default=10.0)
    ap.add_argument("--threshold2", type=float, default=5.0)
    ap.add_argument("--top-n", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.base_dir, exist_ok=True)

    shapes_list = load_and_rotate(args.input)
    df_shapes = pd.DataFrame(shapes_list)

    df_metrics = measure(df_shapes)
    volume_by_seq = dict(zip(df_metrics["seq_no"], df_metrics["volume"]))
    metrics_by_seq = df_metrics.set_index("seq_no").to_dict("index")

    viz_records, selected_seq_nos = filter_records(df_shapes, volume_by_seq, args.min_volume, args.top_n)
    bracket_seq = slice_brackets(args.rank, selected_seq_nos, shapes_list, df_shapes,
                                 volume_by_seq, args.threshold1, args.threshold2)
    instrument_seq = set(selected_seq_nos) - set(bracket_seq)

    def category(seq):
        if seq in bracket_seq:
            return "bracket"
        if seq in instrument_seq:
            return "instrument"
        return "ignored"

    rows = []
    for rec in shapes_list:
        seq = rec["seq_no"]
        cat = category(seq)
        m = metrics_by_seq.get(seq, {})
        vol = m.get("volume")
        # thickness only matters for the real parts; skip the heavy area calc for ignored
        if cat in ("instrument", "bracket"):
            area = surface_area(rec["shape"])
            thick = eff_thickness(vol, area)
        else:
            area = thick = None
        dims = [m.get("x_length"), m.get("y_length"), m.get("z_length")]
        min_dim = min([d for d in dims if d is not None], default=None)
        rows.append({
            "seq_no": seq,
            "name": rec["name"],
            "category": cat,
            "volume_mm3": vol,
            "surface_area_mm2": area,
            "x_length_mm": dims[0],
            "y_length_mm": dims[1],
            "z_length_mm": dims[2],
            "min_dim_mm": min_dim,
            "eff_thickness_mm": round(thick, 3) if thick else None,
            "material": "UNKNOWN",  # set after we see the thickness distribution
        })

    df = pd.DataFrame(rows).sort_values(["category", "seq_no"]).reset_index(drop=True)

    out_path = os.path.join(args.base_dir, args.out)
    df.to_excel(out_path, index=False)
    df.to_csv(os.path.join(args.base_dir, os.path.splitext(args.out)[0] + ".csv"), index=False)

    # ---- report distinct colours so we can build the legend -----------------
    print("\n" + "=" * 70)
    print(f"Wrote {len(df)} parts -> {out_path}")
    print(f"  instruments={ (df.category=='instrument').sum() }  "
          f"brackets={ (df.category=='bracket').sum() }  "
          f"ignored={ (df.category=='ignored').sum() }")
    real = df[df.category.isin(["instrument", "bracket"])].copy()
    print("\nEFFECTIVE THICKNESS (mm) distribution for real parts:")
    print(real["eff_thickness_mm"].describe().to_string())
    print("\nParts sorted by thickness (look for natural silicone/PP/metal groupings):")
    cols = ["seq_no", "name", "category", "eff_thickness_mm", "min_dim_mm", "volume_mm3"]
    print(real.sort_values("eff_thickness_mm")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
