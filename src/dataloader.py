import os
import glob
import random
from typing import Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


CLASS_NAMES = [
    "call", "dislike", "like", "ok", "one",
    "palm", "peace", "rock", "stop", "three"
]
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS_NAME = {i: name for name, i in CLASS_NAME_TO_ID.items()}


def parse_class_id_from_path(path: str) -> int:
    """
    Parse gesture class from paths such as:
        .../G01_call/depth/frame_0001.png
        .../G02_dislike/depth/frame_0001.png
    """
    parts = os.path.normpath(path).split(os.sep)
    gesture_name = None

    for p in reversed(parts):
        if "_" in p and len(p) >= 2 and p[0] == "G":
            gesture_name = p.split("_", 1)[1]
            break

    if gesture_name is None:
        for p in reversed(parts[:-1]):
            low = p.lower()
            if low in CLASS_NAME_TO_ID:
                gesture_name = low
                break

    if gesture_name is None:
        raise ValueError(f"Cannot parse class name from path: {path}")

    gesture_name = gesture_name.lower()
    if gesture_name not in CLASS_NAME_TO_ID:
        raise ValueError(f"Unknown gesture name '{gesture_name}' from path {path}.")
    return CLASS_NAME_TO_ID[gesture_name]


def load_depth(depth_path: str, image_size: Tuple[int, int]) -> np.ndarray:
    """
    Load depth image and resize to target size.

    Current behavior:
    - Resize using nearest-neighbor interpolation
    - Convert to float32
    - Normalize per image to [0, 1] for numerical stability

    Note:
    If the dataset contains true metric 16-bit depth, a fixed sensor-aware
    normalization would be more physically meaningful than per-image scaling.
    """
    img = Image.open(depth_path)
    img = img.resize(image_size, Image.NEAREST)

    arr = np.array(img)
    if arr.ndim == 3:
        arr = arr[..., 0]

    arr = arr.astype(np.float32)

    maxv = float(arr.max()) if arr.size > 0 else 1.0
    if maxv > 0:
        arr = arr / maxv

    return arr


def remove_isolated_points_from_mask(mask: np.ndarray, min_neighbors: int = 1) -> np.ndarray:
    """
    A lightweight denoising step on the valid-depth mask.

    For each valid pixel, count valid neighbors in its 8-neighborhood.
    Keep the pixel only if it has at least `min_neighbors` valid neighbors.

    This helps suppress isolated speckles without performing hand segmentation.
    """
    if mask.size == 0:
        return mask

    padded = np.pad(mask.astype(np.uint8), ((1, 1), (1, 1)), mode="constant")
    neighbor_count = np.zeros_like(mask, dtype=np.uint8)

    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            neighbor_count += padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]

    filtered = mask & (neighbor_count >= min_neighbors)
    return filtered


def depth_to_point_cloud(
    depth: np.ndarray,
    eps: float = 1e-6,
    denoise: bool = True,
    min_neighbors: int = 1,
) -> np.ndarray:
    """
    Convert ALL valid depth pixels into a point cloud.

    This intentionally does NOT perform foreground/hand segmentation.
    It follows a classification-only pipeline:
        valid depth -> point cloud -> sampling -> normalization

    Args:
        depth: (H, W) float32 depth map
        eps: pixels with depth <= eps are considered invalid
        denoise: whether to remove isolated valid pixels
        min_neighbors: minimum number of valid 8-neighbors to keep a pixel

    Returns:
        points: (N, 3) with columns [x, y, z]
    """
    h, w = depth.shape

    valid = depth > eps
    if denoise:
        valid = remove_isolated_points_from_mask(valid, min_neighbors=min_neighbors)

    if valid.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)

    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    x = xs[valid]
    y = ys[valid]
    z = depth[valid]

    # Normalize image-plane coordinates into [-1, 1]
    x = (x / max(w - 1, 1)) * 2.0 - 1.0
    y = (y / max(h - 1, 1)) * 2.0 - 1.0

    points = np.stack([x, y, z], axis=1).astype(np.float32)
    return points


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """
    Normalize point cloud to zero-mean and unit sphere.
    """
    if len(points) == 0:
        return points.astype(np.float32)

    centroid = points.mean(axis=0, keepdims=True)
    points = points - centroid

    scale = np.sqrt((points ** 2).sum(axis=1)).max()
    if scale > 1e-8:
        points = points / scale

    return points.astype(np.float32)


def sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    """
    Randomly sample a fixed number of points.

    - If N >= num_points: sample without replacement
    - If N < num_points: sample with replacement
    """
    n = len(points)
    if n == 0:
        return np.zeros((num_points, 3), dtype=np.float32)

    replace = n < num_points
    idx = np.random.choice(n, size=num_points, replace=replace)
    return points[idx].astype(np.float32)


def random_rotate_z(points: np.ndarray, max_angle_deg: float = 10.0) -> np.ndarray:
    """
    Mild in-plane rotation around z axis.

    Kept conservative because aggressive rotation may alter gesture semantics.
    """
    if len(points) == 0:
        return points

    theta = np.deg2rad(np.random.uniform(-max_angle_deg, max_angle_deg))
    cos_t = np.cos(theta).astype(np.float32)
    sin_t = np.sin(theta).astype(np.float32)

    rot = np.array([
        [cos_t, -sin_t, 0.0],
        [sin_t,  cos_t, 0.0],
        [0.0,    0.0,   1.0],
    ], dtype=np.float32)

    return points @ rot.T


def random_jitter_point_cloud(points: np.ndarray, sigma: float = 0.01, clip: float = 0.03) -> np.ndarray:
    """
    Apply Gaussian jitter to point coordinates.
    """
    if len(points) == 0:
        return points

    jitter = np.clip(
        sigma * np.random.randn(*points.shape),
        -clip,
        clip
    ).astype(np.float32)

    points = points + jitter
    return points


def random_scale_point_cloud(
    points: np.ndarray,
    scale_low: float = 0.95,
    scale_high: float = 1.05,
) -> np.ndarray:
    """
    Mild random scaling.
    """
    if len(points) == 0:
        return points

    scale = np.random.uniform(scale_low, scale_high)
    points[:, 0:3] *= scale
    return points


class HandGesturePointCloudDataset(Dataset):
    """
    Depth-to-point-cloud dataset for gesture classification.

    Pipeline:
        depth image
        -> valid-depth extraction (no segmentation)
        -> point cloud conversion
        -> fixed-point random sampling
        -> optional augmentation
        -> normalization
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        val_ratio: float = 0.2,
        image_size: Tuple[int, int] = (256, 256),
        num_points: int = 2048,
        seed: int = 42,
        augment: bool = False,
    ):
        super().__init__()
        assert split in ("train", "val", "all")

        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.num_points = num_points
        self.seed = seed
        self.augment = augment

        pattern = os.path.join(root_dir, "**", "depth", "*.png")
        all_depth_paths = sorted(glob.glob(pattern, recursive=True))
        print(f"[PointCloudDataset] Found {len(all_depth_paths)} depth images under {root_dir}.")

        all_samples = []
        skipped_label_error = 0

        for depth_path in all_depth_paths:
            try:
                class_id = parse_class_id_from_path(depth_path)
            except ValueError as e:
                print(f"[PointCloudDataset][Warning] {e} -> skipped")
                skipped_label_error += 1
                continue

            all_samples.append({
                "depth": depth_path,
                "label": class_id,
            })

        random.Random(seed).shuffle(all_samples)

        if split == "all":
            self.samples = all_samples
        else:
            split_idx = int(len(all_samples) * (1.0 - val_ratio))
            if split == "train":
                self.samples = all_samples[:split_idx]
            else:
                self.samples = all_samples[split_idx:]

        print(f"[PointCloudDataset] Split='{split}', samples: {len(self.samples)}")
        if skipped_label_error > 0:
            print(f"[PointCloudDataset] Skipped {skipped_label_error} (label parse error).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]

        depth = load_depth(item["depth"], self.image_size)

        points = depth_to_point_cloud(
            depth=depth,
            eps=1e-6,
            denoise=True,
            min_neighbors=1,
        )

        points = sample_points(points, self.num_points)

        if self.augment:
            # Mild augmentation only
            points = random_rotate_z(points, max_angle_deg=10.0)
            points = random_jitter_point_cloud(points, sigma=0.01, clip=0.03)
            points = random_scale_point_cloud(points, scale_low=0.95, scale_high=1.05)

        # Normalize after augmentation so the final input remains stable
        points = normalize_point_cloud(points)

        points = torch.from_numpy(points).float()
        label = torch.tensor(item["label"], dtype=torch.long)
        return points, label