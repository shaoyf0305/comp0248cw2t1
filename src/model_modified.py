import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================
# utils
# ============================================

def square_distance(src, dst):
    """
    src: B,N,3
    dst: B,M,3
    return: B,N,M
    """
    return torch.sum((src[:, :, None] - dst[:, None]) ** 2, dim=-1)


def index_points(points, idx):
    """
    points: B,N,C
    idx: B,S or B,S,K
    """
    B = points.shape[0]
    batch_indices = torch.arange(B, device=points.device)

    if idx.dim() == 2:
        return points[batch_indices[:, None], idx]
    else:
        return points[batch_indices[:, None, None], idx]


def farthest_point_sample(xyz, npoint):
    """
    xyz: B,N,3
    return: B,npoint
    """
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(xyz.device)
    distance = torch.ones(B, N).to(xyz.device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(xyz.device)

    for i in range(npoint):
        centroids[:, i] = farthest
        batch_indices = torch.arange(B, dtype=torch.long, device=xyz.device)
        centroid = xyz[batch_indices, farthest].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=1)[1]

    return centroids


def knn_point(k, xyz, new_xyz):
    """
    xyz: B,N,3
    new_xyz: B,S,3
    return: B,S,k
    """
    dist = square_distance(new_xyz, xyz)
    _, idx = torch.topk(dist, k, dim=-1, largest=False)
    return idx


# ============================================
# Set Abstraction (核心)
# ============================================

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, k, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.k = k

        layers = []
        last_c = in_channel + 3  # 拼接 xyz
        for out_c in mlp:
            layers.append(nn.Conv2d(last_c, out_c, 1))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU())
            last_c = out_c

        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, points):
        """
        xyz: B,N,3
        points: B,N,C
        """
        B, N, _ = xyz.shape

        # 1. sampling
        fps_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, fps_idx)  # B,S,3

        # 2. grouping
        idx = knn_point(self.k, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx)  # B,S,K,3
        grouped_xyz -= new_xyz.unsqueeze(2)

        if points is not None:
            grouped_points = index_points(points, idx)  # B,S,K,C
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz

        # 3. MLP
        new_points = new_points.permute(0, 3, 1, 2)  # B,C,S,K
        new_points = self.mlp(new_points)

        # 4. max pool
        new_points = torch.max(new_points, dim=-1)[0]  # B,C,S

        new_xyz = new_xyz
        new_points = new_points.permute(0, 2, 1)  # B,S,C

        return new_xyz, new_points


# ============================================
# PointNet++ classifier
# ============================================

class PointNet2Cls(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # 层1
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            k=32,
            in_channel=0,
            mlp=[64, 64, 128]
        )

        # 层2
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            k=32,
            in_channel=128,
            mlp=[128, 128, 256]
        )

        # global
        self.fc1 = nn.Linear(256, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.4)

        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.4)

        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        x: B,N,3
        """
        xyz = x
        points = None

        xyz, points = self.sa1(xyz, points)
        xyz, points = self.sa2(xyz, points)

        # global pooling
        x = torch.max(points, dim=1)[0]

        # classifier
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)

        return x 