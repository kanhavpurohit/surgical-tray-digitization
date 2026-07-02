"""
Geometry-based part classification from CAD shape descriptors.

Two classifiers trained on per-part shape descriptors extracted from the tray
CAD (volume, bounding-box lengths, effective wall thickness, bounding-box
solidity, face count):

  1. category  : instrument  vs  bracket
  2. material  : metal / PP / silicone

The descriptors are the geometry features the extraction pipeline already
computes per solid (see build_parts_excel.py / run_tray_pipeline.py); here we
learn to predict the human labels from them. Evaluated with stratified k-fold
cross-validation so the reported accuracy is out-of-sample.

    python classify_parts.py --data DELIVERABLE_5trays.csv
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# max_thickness_mm is intentionally excluded: it is only populated for
# brackets (NaN for every instrument), so it would both leak the category
# label and discard all instruments. We classify from descriptors that exist
# for every part.
FEATURES = ["volume_mm3", "x_length_mm", "y_length_mm", "z_length_mm",
            "min_dim_mm", "eff_thickness_mm", "solidity", "n_faces"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=[c for c in FEATURES if c in df.columns])
    return df


def evaluate(df: pd.DataFrame, target: str, n_splits: int = 5, seed: int = 42):
    feats = [f for f in FEATURES if f in df.columns]
    sub = df.dropna(subset=[target])
    X = sub[feats].to_numpy(dtype=float)
    y = sub[target].astype(str).to_numpy()

    # log-scale volume/faces span many orders of magnitude
    Xl = X.copy()
    for j, f in enumerate(feats):
        if f in ("volume_mm3", "n_faces"):
            Xl[:, j] = np.log1p(Xl[:, j])

    clf = RandomForestClassifier(n_estimators=400, max_depth=None,
                                 class_weight="balanced", random_state=seed, n_jobs=-1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_pred = cross_val_predict(clf, Xl, y, cv=skf, n_jobs=-1)

    acc = accuracy_score(y, y_pred)
    print(f"\n=== {target}  ({len(y)} parts, {n_splits}-fold CV) ===")
    print(f"distribution: {dict(pd.Series(y).value_counts())}")
    print(f"cross-validated accuracy: {acc*100:.1f}%\n")
    print(classification_report(y, y_pred, digits=3, zero_division=0))
    print("confusion matrix (rows=true):")
    labels = sorted(np.unique(y))
    print(pd.DataFrame(confusion_matrix(y, y_pred, labels=labels),
                       index=labels, columns=labels).to_string())

    clf.fit(Xl, y)
    imp = sorted(zip(feats, clf.feature_importances_), key=lambda t: -t[1])
    print("\ntop feature importances:")
    for f, v in imp[:5]:
        print(f"  {f:<18} {v:.3f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="DELIVERABLE_5trays.csv")
    args = ap.parse_args()
    df = load(args.data)
    print(f"loaded {len(df)} labelled parts from {args.data}")
    evaluate(df, "category")
    evaluate(df, "material")


if __name__ == "__main__":
    main()
