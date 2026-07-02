# DGCNN part-identity embeddings

Point-cloud embeddings for **cross-tray part identity**: the same physical part
(same part number) should map to nearby embeddings regardless of how it is
oriented or placed in a tray. Each part is sampled to a 2048-point cloud and
encoded by a DGCNN (EdgeConv graph features + channel attention) into a
256-D L2-normalised vector; nearest-neighbour search then matches parts.

## Attribution

- **Base encoder** (`ImprovedDGCNNEncoder`, NT-Xent objective, the trained
  `weights/dgcnn_encoder_base.pth`) is from the team's **CAD Similarity
  Matcher**, authored by Shivansh Pal
  (github.com/Majesticlord4314/CAD-SIMILARITY-FINAL). Vendored here so the
  identity stage of the pipeline is self-contained.
- **This repo's contribution** is `finetune_identity.py`: pose/sampling-augmented
  self-supervised contrastive fine-tuning that makes the embeddings more
  pose-invariant.

## Result

On the tray-10 identity set (434 parts, 76 of which recur), top-1
nearest-neighbour part-identity precision:

| Encoder | NN-1 identity precision |
|---------|------------------------:|
| Base (Shivansh) | 68.4% |
| **Fine-tuned (ours)** | **76.3%**  (+7.9pp) |

No identity labels are used in fine-tuning — positives are two augmented views
(random SO(3) rotation + point resampling + jitter + scaling) of the same point
cloud — so the gain reflects genuinely more pose-invariant representations.

## Usage

```bash
# evaluate base vs fine-tuned encoder
python -m dgcnn.eval_identity --pcs dgcnn/point_clouds

# reproduce the fine-tuning improvement
python -m dgcnn.finetune_identity --pcs dgcnn/point_clouds \
    --base dgcnn/weights/dgcnn_encoder_base.pth \
    --out  dgcnn/weights/dgcnn_encoder_improved.pth
```

Requires `torch` (CUDA recommended); fine-tuning fits a 4GB GPU (batch 8,
1024 points/view). `point_clouds/` holds the preprocessed `<seq>_<part>.npy`
clouds (2048×3).
