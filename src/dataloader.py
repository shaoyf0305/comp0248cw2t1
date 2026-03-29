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
    Load depth image and normalize to [0, 1].

    Note:
    - This matches the simplifying assumption used in your current codebase.
    - If your PNG is truly 16-bit metric depth, replace this with a sensor-
      specific normalization / scaling rule.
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


def depth_to_point_cloud(depth, eps=1e-6, delta=0.1): # foreground extraction!
    h, w = depth.shape
    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    valid = depth > eps
    if valid.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # ⭐ 关键：只保留最近的一层（大概率是手）
    z_valid = depth[valid]
    z_min = z_valid.min()

    mask = valid & (depth <= z_min + delta)

    if mask.sum() == 0:
        mask = valid

    z = depth[mask]
    x = xs[mask]
    y = ys[mask]

    x = (x / (w - 1)) * 2 - 1
    y = (y / (h - 1)) * 2 - 1

    points = np.stack([x, y, z], axis=1).astype(np.float32)
    return points


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points

    centroid = points.mean(axis=0, keepdims=True)
    points = points - centroid
    scale = np.sqrt((points ** 2).sum(axis=1)).max()
    if scale > 1e-8:
        points = points / scale
    return points.astype(np.float32)


def sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros((num_points, 3), dtype=np.float32)

    replace = n < num_points
    idx = np.random.choice(n, size=num_points, replace=replace)
    return points[idx].astype(np.float32)


def random_point_dropout(points: np.ndarray, max_dropout_ratio: float = 0.875) -> np.ndarray:
    if len(points) == 0:
        return points
    dropout_ratio = np.random.random() * max_dropout_ratio
    drop_idx = np.where(np.random.random((points.shape[0])) <= dropout_ratio)[0]
    if len(drop_idx) > 0:
        points[drop_idx, :] = points[0, :]
    return points


def random_scale_point_cloud(points: np.ndarray, scale_low: float = 0.8, scale_high: float = 1.25) -> np.ndarray:
    scale = np.random.uniform(scale_low, scale_high)
    points[:, 0:3] *= scale
    return points


def random_shift_point_cloud(points: np.ndarray, shift_range: float = 0.1) -> np.ndarray:
    shifts = np.random.uniform(-shift_range, shift_range, 3)
    points[:, 0:3] += shifts
    return points


def random_rotate_z(points: np.ndarray) -> np.ndarray:
    theta = np.random.uniform(0.0, 2.0 * np.pi)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rot = np.array([
        [cos_t, -sin_t, 0.0],
        [sin_t,  cos_t, 0.0],
        [0.0,    0.0,   1.0],
    ], dtype=np.float32)
    return points @ rot.T


class HandGesturePointCloudDataset(Dataset):
    """
    Task 1 dataset:
    - depth only
    - depth -> point cloud
    - returns (points, label)

    Expected layout is compatible with the original code base:
        root_dir/**/depth/*.png
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        val_ratio: float = 0.2,
        image_size: Tuple[int, int] = (256, 256),
        num_points: int = 1024,
        seed: int = 42,
        augment: bool = False,
    ):
        super().__init__()
        assert split in ("train", "val", "all")
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.num_points = num_points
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
        points = depth_to_point_cloud(depth)
        points = normalize_point_cloud(points)
        points = sample_points(points, self.num_points)

        if self.augment:
            points = random_point_dropout(points)
            points = random_scale_point_cloud(points)
            points = random_shift_point_cloud(points)
            points = random_rotate_z(points)

        points = torch.from_numpy(points).float()
        label = torch.tensor(item["label"], dtype=torch.long)
        return points, label
