import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================
# utils
# ============================================

def square_distance(src, dst):
    """
    Calculate Euclidean squared distance.

    Args:
        src: (B, N, 3)
        dst: (B, M, 3)

    Returns:
        dist: (B, N, M)
    """
    return torch.sum((src[:, :, None, :] - dst[:, None, :, :]) ** 2, dim=-1)


def index_points(points, idx):
    """
    Index point/features by idx.

    Args:
        points: (B, N, C)
        idx: (B, S) or (B, S, K)

    Returns:
        new_points:
            if idx is (B, S)   -> (B, S, C)
            if idx is (B,S,K)  -> (B, S, K, C)
    """
    B = points.shape[0]
    batch_indices = torch.arange(B, device=points.device)

    if idx.dim() == 2:
        return points[batch_indices[:, None], idx]
    elif idx.dim() == 3:
        return points[batch_indices[:, None, None], idx]
    else:
        raise ValueError(f"Unsupported idx shape: {idx.shape}")


def farthest_point_sample(xyz, npoint):
    """
    Farthest Point Sampling (FPS)

    Args:
        xyz: (B, N, 3)
        npoint: int

    Returns:
        centroids: (B, npoint)
    """
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.ones(B, N, device=xyz.device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=xyz.device)
    batch_indices = torch.arange(B, dtype=torch.long, device=xyz.device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest].view(B, 1, 3)  # (B,1,3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)        # (B,N)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=1)[1]

    return centroids


def knn_point(k, xyz, new_xyz):
    """
    KNN search.

    Args:
        k: int
        xyz: (B, N, 3)
        new_xyz: (B, S, 3)

    Returns:
        idx: (B, S, k)
    """
    dist = square_distance(new_xyz, xyz)  # (B,S,N)
    _, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=False)
    return idx


# ============================================
# Set Abstraction
# ============================================

class PointNetSetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction with:
      1) FPS sampling
      2) KNN grouping
      3) shared MLP
      4) max pooling
    """
    def __init__(self, npoint, k, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.k = k

        layers = []
        last_c = in_channel + 3  # concatenate relative xyz
        for out_c in mlp:
            layers.append(nn.Conv2d(last_c, out_c, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            last_c = out_c

        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, points):
        """
        Args:
            xyz: (B, N, 3)
            points: (B, N, C) or None

        Returns:
            new_xyz: (B, S, 3)
            new_points: (B, S, C_out)
        """
        # 1. sampling
        fps_idx = farthest_point_sample(xyz, self.npoint)   # (B,S)
        new_xyz = index_points(xyz, fps_idx)                # (B,S,3)

        # 2. grouping
        idx = knn_point(self.k, xyz, new_xyz)               # (B,S,K)
        grouped_xyz = index_points(xyz, idx)                # (B,S,K,3)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)    # relative xyz

        if points is not None:
            grouped_points = index_points(points, idx)      # (B,S,K,C)
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz                        # (B,S,K,3)

        # 3. shared MLP
        new_points = new_points.permute(0, 3, 1, 2).contiguous()  # (B,C,S,K)
        new_points = self.mlp(new_points)                          # (B,C',S,K)

        # 4. local max pooling
        new_points = torch.max(new_points, dim=-1)[0]              # (B,C',S)
        new_points = new_points.permute(0, 2, 1).contiguous()      # (B,S,C')

        return new_xyz, new_points


class PointNetSetAbstractionGlobal(nn.Module):
    """
    Global Set Abstraction:
    group all points into one set, then shared MLP + max pooling.
    """
    def __init__(self, in_channel, mlp):
        super().__init__()

        layers = []
        last_c = in_channel + 3
        for out_c in mlp:
            layers.append(nn.Conv2d(last_c, out_c, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            last_c = out_c

        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, points):
        """
        Args:
            xyz: (B, N, 3)
            points: (B, N, C) or None

        Returns:
            new_xyz: (B, 1, 3)
            new_points: (B, 1, C_out)
        """
        B, N, _ = xyz.shape

        # group all points into one local region
        grouped_xyz = xyz.unsqueeze(1)  # (B,1,N,3)

        # use centered coordinates for a slightly stabler global feature
        center = xyz.mean(dim=1, keepdim=True).unsqueeze(2)  # (B,1,1,3)
        grouped_xyz = grouped_xyz - center

        if points is not None:
            grouped_points = points.unsqueeze(1)             # (B,1,N,C)
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz

        new_points = new_points.permute(0, 3, 1, 2).contiguous()   # (B,C,1,N)
        new_points = self.mlp(new_points)                           # (B,C',1,N)
        new_points = torch.max(new_points, dim=-1)[0]               # (B,C',1)
        new_points = new_points.permute(0, 2, 1).contiguous()       # (B,1,C')

        new_xyz = torch.zeros(B, 1, 3, device=xyz.device, dtype=xyz.dtype)
        return new_xyz, new_points


# ============================================
# PointNet++ classifier
# ============================================

class PointNet2Cls(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # SA1: N -> 512
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            k=32,
            in_channel=0,
            mlp=[64, 64, 128]
        )

        # SA2: 512 -> 128
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            k=32,
            in_channel=128,
            mlp=[128, 128, 256]
        )

        # SA3: 128 -> global
        self.sa3 = PointNetSetAbstractionGlobal(
            in_channel=256,
            mlp=[256, 512, 1024]
        )

        # classifier head
        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)

        self.fc2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)

        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        """
        Args:
            x: (B, N, 3)

        Returns:
            log_probs: (B, num_classes)
        """
        xyz = x
        points = None

        xyz, points = self.sa1(xyz, points)   # (B,512,3), (B,512,128)
        xyz, points = self.sa2(xyz, points)   # (B,128,3), (B,128,256)
        xyz, points = self.sa3(xyz, points)   # (B,1,3),   (B,1,1024)

        x = points.squeeze(1)                 # (B,1024)

        x = self.drop1(F.relu(self.bn1(self.fc1(x)), inplace=True))
        x = self.drop2(F.relu(self.bn2(self.fc2(x)), inplace=True))
        x = self.fc3(x)

        # Important:
        # This matches the common PointNetLoss implementation using F.nll_loss
        x = F.log_softmax(x, dim=1)

        return x