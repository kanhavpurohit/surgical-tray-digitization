"""
DGCNN point-cloud encoder for surgical-part identity embeddings.

ARCHITECTURE CREDIT: the ImprovedDGCNNEncoder (EdgeConv graph features + a
channel-attention head, 256-D L2-normalised embeddings) and the NT-Xent
contrastive objective are from the team's CAD Similarity Matcher, authored by
Shivansh Pal (github.com/Majesticlord4314/CAD-SIMILARITY-FINAL).

This copy is vendored here so the identity component of the tray-digitization
pipeline is self-contained. The fine-tuning improvement in `finetune_identity.py`
(pose/sampling-augmented contrastive fine-tuning) is this repo's contribution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    return pairwise_distance.topk(k=k, dim=-1)[1]


def get_graph_feature(x, k=20):
    batch_size = x.size(0)
    num_points = x.size(2)
    idx = knn(x, k=k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)
    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, -1)
    x = x.view(batch_size, num_points, 1, -1).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3)
    return feature.permute(0, 3, 1, 2)


class ImprovedDGCNNEncoder(nn.Module):
    """DGCNN with channel attention -> 256-D L2-normalised embedding."""
    def __init__(self, emb_dim=256, k=20):
        super().__init__()
        self.k = k
        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(128, 64, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(128, 128, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(256, 256, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2))
        self.attention = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 512), nn.Sigmoid())
        self.lin = nn.Sequential(nn.Linear(512, emb_dim), nn.BatchNorm1d(emb_dim), nn.Dropout(0.3))

    def forward(self, x):
        x1 = self.conv1(get_graph_feature(x, self.k)).max(dim=-1)[0]
        x2 = self.conv2(get_graph_feature(x1, self.k)).max(dim=-1)[0]
        x3 = self.conv3(get_graph_feature(x2, self.k)).max(dim=-1)[0]
        x4 = self.conv4(get_graph_feature(x3, self.k)).max(dim=-1)[0]
        x = torch.cat([x1, x2, x3, x4], dim=1).max(dim=-1)[0]
        x = x * self.attention(x)
        return F.normalize(self.lin(x), p=2, dim=1)


class NTXentLoss(nn.Module):
    """Normalised temperature-scaled cross-entropy (SimCLR) loss."""
    def __init__(self, temperature=0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        b = z1.shape[0]
        z = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)
        sim = torch.mm(z, z.t()) / self.temperature
        labels = torch.arange(b, device=z.device)
        labels = torch.cat([labels + b, labels])
        sim = sim.masked_fill(torch.eye(2 * b, device=z.device).bool(), -1e9)
        return F.cross_entropy(sim, labels)
