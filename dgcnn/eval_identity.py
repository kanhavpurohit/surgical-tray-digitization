"""
Evaluate cross-tray part-identity retrieval: for every part that recurs in the
set, check whether its nearest neighbour in embedding space is the same part
number (top-1 identity precision). Compares the base encoder vs the fine-tuned
encoder.

    python -m dgcnn.eval_identity --pcs dgcnn/point_clouds
"""
from __future__ import annotations
import argparse
import torch

from dgcnn.model import ImprovedDGCNNEncoder
from dgcnn.finetune_identity import load_pcs, embed, nn1_identity


def score(weights, P, keys, dev):
    m = ImprovedDGCNNEncoder(emb_dim=256, k=20).to(dev)
    sd = torch.load(weights, map_location=dev, weights_only=False)
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = sd['model_state_dict']
    m.load_state_dict(sd, strict=False)
    acc, nrec = nn1_identity(embed(m, P, dev), keys)
    return acc, nrec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcs", default="dgcnn/point_clouds")
    ap.add_argument("--base", default="dgcnn/weights/dgcnn_encoder_base.pth")
    ap.add_argument("--improved", default="dgcnn/weights/dgcnn_encoder_improved.pth")
    args = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    P, keys = load_pcs(args.pcs)
    b, nrec = score(args.base, P, keys, dev)
    i, _ = score(args.improved, P, keys, dev)
    print(f"parts: {len(P)}   recurring (identity-testable): {nrec}")
    print(f"base encoder      NN-1 identity precision: {b:.1f}%")
    print(f"fine-tuned (ours) NN-1 identity precision: {i:.1f}%   (+{i - b:.1f}pp)")


if __name__ == "__main__":
    main()
