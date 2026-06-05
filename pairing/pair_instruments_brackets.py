"""
Instrument <-> Bracket spatial pairing for the Stryker tray pipeline.

Runs AFTER the existing separation step in the extractor notebooks. It reuses the
in-memory OCC shapes (exact B-rep geometry, no STL re-meshing) so it must run in
the `stryker_env` conda environment that has pythonocc-core==7.9.0.

Inputs it expects (all already defined by the notebook):
    df_shapes       : DataFrame with columns ['seq_no','name','shape', ...] in the
                      SHARED (rotated) tray coordinate frame.
    bracket_seq_nos : iterable of seq_no that the slicing classified as brackets
                      (the notebook's `slice_seq_nos`).
    instr_seq_nos   : iterable of seq_no classified as instruments
                      (the notebook's `remaining_seq_nos`).

Core idea: in the assembled tray a bracket that HOLDS an instrument physically
touches it, so the exact minimum surface distance between the two solids is ~0.
We combine that contact signal with XY footprint overlap and Z adjacency, then
assign every (instrument, bracket) pair whose score clears a threshold
(many-to-many: an instrument may use several brackets and vice-versa).

Typical use in a notebook cell:

    from pair_instruments_brackets import pair_brackets_to_instruments, evaluate
    df_pairs = pair_brackets_to_instruments(df_shapes, slice_seq_nos, remaining_seq_nos)
    df_pairs.to_csv("results_tray11/instrument_bracket_pairs.csv", index=False)
    # if you have ground truth:
    print(evaluate(df_pairs, "ground_truth.csv"))
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _bbox(shape) -> Tuple[float, float, float, float, float, float]:
    box = Bnd_Box()
    brepbndlib_Add(shape, box)
    return box.Get()  # xmin, ymin, zmin, xmax, ymax, zmax


def _xy_overlap_ratio(a, b) -> float:
    """Area of XY bbox intersection / area of the smaller (instrument) footprint."""
    axmin, aymin, _, axmax, aymax, _ = a
    bxmin, bymin, _, bxmax, bymax, _ = b
    ox = max(0.0, min(axmax, bxmax) - max(axmin, bxmin))
    oy = max(0.0, min(aymax, bymax) - max(aymin, bymin))
    inter = ox * oy
    area_a = max(1e-9, (axmax - axmin) * (aymax - aymin))
    return inter / area_a


def _z_gap(instr, bracket) -> float:
    """Vertical gap between instrument and bracket Z ranges (0 if they overlap)."""
    _, _, izmin, _, _, izmax = instr
    _, _, bzmin, _, _, bzmax = bracket
    if izmax < bzmin:
        return bzmin - izmax
    if bzmax < izmin:
        return izmin - bzmax
    return 0.0


def _min_distance(shape_a, shape_b) -> float:
    """Exact minimum surface distance between two B-rep solids (mm)."""
    dss = BRepExtrema_DistShapeShape(shape_a, shape_b)
    if dss.IsDone():
        return float(dss.Value())
    return float("inf")


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def pair_brackets_to_instruments(
    df_shapes: pd.DataFrame,
    bracket_seq_nos: Iterable[int],
    instr_seq_nos: Iterable[int],
    *,
    contact_tol: float = 1.0,      # mm: distance <= this counts as "touching"
    min_xy_overlap: float = 0.02,  # require at least this XY footprint overlap to consider a pair
    max_candidate_dist: float = 10.0,  # mm: pairs farther than this are not accepted
    exact_k: int = 6,              # per instrument, run exact distance only on the K best bbox candidates
    score_threshold: float = 0.5,  # final score above which a pair is accepted
    weights: Tuple[float, float, float] = (0.6, 0.3, 0.1),  # (contact, xy_overlap, z_adjacency)
    verbose: bool = True,
) -> pd.DataFrame:
    """Return a long-form DataFrame of accepted (instrument, bracket) pairs with scores.

    Two-stage for speed:
      1. CHEAP prefilter on bounding boxes only - keep brackets whose XY footprint
         overlaps the instrument's; rank them by (overlap desc, z-gap asc).
      2. EXACT BRepExtrema_DistShapeShape on just the top `exact_k` candidates.

    Score in [0,1]:
        contact_score = 1 if min_dist <= contact_tol else linear-decay with distance
        overlap_score = XY footprint overlap ratio (0..1)
        z_score       = 1 if z ranges touch/overlap, decaying with the gap
        score         = weighted sum (weights normalised)
    Many-to-many: every pair clearing `score_threshold` is emitted.
    """
    w_contact, w_overlap, w_z = weights
    w_sum = w_contact + w_overlap + w_z

    by_seq = df_shapes.set_index("seq_no")
    bracket_seq_nos = [s for s in bracket_seq_nos if s in by_seq.index]
    instr_seq_nos = [s for s in instr_seq_nos if s in by_seq.index]

    # precompute bracket bboxes once
    bracket_info = {
        s: {"name": by_seq.at[s, "name"], "shape": by_seq.at[s, "shape"],
            "bbox": _bbox(by_seq.at[s, "shape"])}
        for s in bracket_seq_nos
    }

    rows: List[Dict] = []
    n = len(instr_seq_nos)
    for ii, i_seq in enumerate(instr_seq_nos, 1):
        i_shape = by_seq.at[i_seq, "shape"]
        i_name = by_seq.at[i_seq, "name"]
        i_bbox = _bbox(i_shape)

        # stage 1: cheap bbox prefilter + ranking
        candidates = []
        for b_seq, b in bracket_info.items():
            overlap = _xy_overlap_ratio(i_bbox, b["bbox"])
            if overlap < min_xy_overlap:
                continue
            zgap = _z_gap(i_bbox, b["bbox"])
            candidates.append((b_seq, overlap, zgap))
        candidates.sort(key=lambda c: (-c[1], c[2]))  # overlap desc, z-gap asc
        candidates = candidates[:exact_k]

        if verbose:
            print(f"  [{ii}/{n}] instrument {i_seq} '{i_name}': {len(candidates)} bbox candidates", flush=True)

        # stage 2: exact distance only on the shortlist
        for b_seq, overlap, zgap in candidates:
            b = bracket_info[b_seq]
            dist = _min_distance(i_shape, b["shape"])
            if dist > max_candidate_dist:
                continue

            contact_score = 1.0 if dist <= contact_tol else max(0.0, 1.0 - dist / max_candidate_dist)
            z_score = 1.0 if zgap <= contact_tol else max(0.0, 1.0 - zgap / max_candidate_dist)
            overlap_score = min(1.0, overlap)

            score = (w_contact * contact_score
                     + w_overlap * overlap_score
                     + w_z * z_score) / w_sum

            if score >= score_threshold:
                rows.append({
                    "instrument_seq": i_seq,
                    "instrument_name": i_name,
                    "bracket_seq": b_seq,
                    "bracket_name": b["name"],
                    "min_distance_mm": round(dist, 4),
                    "xy_overlap": round(overlap, 4),
                    "z_gap_mm": round(zgap, 4),
                    "score": round(score, 4),
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["instrument_seq", "score"], ascending=[True, False]).reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=[
            "instrument_seq", "instrument_name", "bracket_seq", "bracket_name",
            "min_distance_mm", "xy_overlap", "z_gap_mm", "score"])
    return df


def best_bracket_per_instrument(df_pairs: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per instrument: its highest-scoring bracket (1:1 view)."""
    if df_pairs.empty:
        return df_pairs
    return (df_pairs.sort_values("score", ascending=False)
            .drop_duplicates("instrument_seq", keep="first")
            .sort_values("instrument_seq").reset_index(drop=True))


# --------------------------------------------------------------------------- #
# Validation against ground truth
# --------------------------------------------------------------------------- #
def evaluate(df_pairs: pd.DataFrame, ground_truth_csv: str,
             instr_col: str = "instrument", bracket_col: str = "bracket") -> Dict[str, float]:
    """Compare predicted pairs to a ground-truth CSV of (instrument, bracket) rows.

    Matches on whatever identifier the ground truth uses (seq_no or name) by trying
    both the *_seq and *_name prediction columns. Returns precision / recall / F1.
    """
    gt = pd.read_csv(ground_truth_csv)
    gt_pairs = set(zip(gt[instr_col].astype(str).str.strip(),
                       gt[bracket_col].astype(str).str.strip()))

    def _pred_set(icol: str, bcol: str):
        return set(zip(df_pairs[icol].astype(str).str.strip(),
                       df_pairs[bcol].astype(str).str.strip()))

    # try name-based then seq-based matching, keep the better overlap
    candidates = []
    for icol, bcol in [("instrument_name", "bracket_name"),
                        ("instrument_seq", "bracket_seq")]:
        if icol in df_pairs.columns and bcol in df_pairs.columns:
            candidates.append(_pred_set(icol, bcol))

    best = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0}
    for pred in candidates:
        tp = len(pred & gt_pairs)
        fp = len(pred - gt_pairs)
        fn = len(gt_pairs - pred)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if f1 >= best["f1"]:
            best = {"precision": round(precision, 4), "recall": round(recall, 4),
                    "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}
    return best
