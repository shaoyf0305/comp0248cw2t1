import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dataloader import (
    HandGesturePointCloudDataset,
    CLASS_NAMES,
    parse_class_id_from_path,
    load_depth,
    depth_to_point_cloud,
    sample_points,
    normalize_point_cloud,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--image_h", type=int, default=256)
    parser.add_argument("--image_w", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=4096)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--index", type=int, default=None, help="Visualize one sample by dataset index")
    parser.add_argument("--random_n", type=int, default=0, help="Visualize N random samples")
    parser.add_argument("--max_show", type=int, default=20, help="Maximum number of samples to show")

    parser.add_argument("--delta", type=float, default=0.05, help="Foreground extraction threshold")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--min_points", type=int, default=32)

    parser.add_argument("--save_dir", type=str, default=None, help="Optional directory to save figures")
    parser.add_argument("--no_show", action="store_true", help="Do not pop up figures")
    return parser.parse_args()


def compute_masks(depth: np.ndarray, eps: float, delta: float, min_points: int):
    """
    Reproduce the mask logic used in depth_to_point_cloud for visualization.
    """
    valid = depth > eps

    if valid.sum() == 0:
        mask = np.zeros_like(valid, dtype=bool)
        z_min = None
        fallback_used = True
        return valid, mask, z_min, fallback_used

    z_valid = depth[valid]
    z_min = float(z_valid.min())

    mask = valid & (depth <= z_min + delta)
    fallback_used = False

    if int(mask.sum()) < min_points:
        mask = valid
        fallback_used = True

    return valid, mask, z_min, fallback_used


def load_raw_depth_image(depth_path: str, image_size):
    """
    Load raw depth for display only.
    """
    img = Image.open(depth_path)
    img = img.resize(image_size, Image.NEAREST)
    arr = np.array(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def equal_axis_3d(ax, points):
    if len(points) == 0:
        return

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    max_range = np.array([
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min(),
    ]).max() / 2.0

    if max_range < 1e-8:
        max_range = 1.0

    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)


def visualize_sample(sample_idx, sample_info, args):
    depth_path = sample_info["depth"]
    label_id = sample_info["label"]
    label_name = CLASS_NAMES[label_id]

    image_size = (args.image_w, args.image_h)

    raw_depth = load_raw_depth_image(depth_path, image_size=image_size)
    depth = load_depth(depth_path, image_size=image_size)

    valid, fg_mask, z_min, fallback_used = compute_masks(
        depth=depth,
        eps=args.eps,
        delta=args.delta,
        min_points=args.min_points,
    )

    pc_before_sample = depth_to_point_cloud(
        depth=depth,
        eps=args.eps,
        denoise=True,
        min_neighbors=1,
    )
    pc_sampled = sample_points(pc_before_sample, args.num_points)
    pc_norm = normalize_point_cloud(pc_sampled)

    fig = plt.figure(figsize=(16, 10))

    ax1 = fig.add_subplot(2, 3, 1)
    im1 = ax1.imshow(raw_depth)
    ax1.set_title("Raw depth image")
    ax1.axis("off")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(2, 3, 2)
    im2 = ax2.imshow(depth, cmap="viridis")
    ax2.set_title("Normalized depth")
    ax2.axis("off")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(valid, cmap="gray")
    ax3.set_title(f"Valid mask\n(valid pixels={int(valid.sum())})")
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.imshow(fg_mask, cmap="gray")
    title_mask = f"Foreground mask\n(mask pixels={int(fg_mask.sum())}"
    if z_min is not None:
        title_mask += f", z_min={z_min:.4f}"
    title_mask += ")"
    if fallback_used:
        title_mask += "\n[fallback to valid]"
    ax4.set_title(title_mask)
    ax4.axis("off")

    ax5 = fig.add_subplot(2, 3, 5, projection="3d")
    if len(pc_before_sample) > 0:
        ax5.scatter(pc_before_sample[:, 0], pc_before_sample[:, 1], pc_before_sample[:, 2], s=2)
        equal_axis_3d(ax5, pc_before_sample)
    ax5.set_title(f"Point cloud before sampling\nN={len(pc_before_sample)}")
    ax5.set_xlabel("x")
    ax5.set_ylabel("y")
    ax5.set_zlabel("z")

    ax6 = fig.add_subplot(2, 3, 6, projection="3d")
    if len(pc_norm) > 0:
        ax6.scatter(pc_norm[:, 0], pc_norm[:, 1], pc_norm[:, 2], s=3)
        equal_axis_3d(ax6, pc_norm)
    ax6.set_title(f"Sampled + normalized point cloud\nN={len(pc_norm)}")
    ax6.set_xlabel("x")
    ax6.set_ylabel("y")
    ax6.set_zlabel("z")

    fig.suptitle(
        f"idx={sample_idx} | class={label_name} ({label_id})\n{depth_path}",
        fontsize=12
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    if args.save_dir is not None:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"extract_idx{sample_idx:05d}_{label_name}.png"
        fig.savefig(save_dir / out_name, dpi=160, bbox_inches="tight")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


def main():
    args = parse_args()
    random.seed(args.seed)

    dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split=args.split,
        val_ratio=args.val_ratio,
        image_size=(args.image_w, args.image_h),
        num_points=args.num_points,
        seed=args.seed,
        augment=False,
    )

    print(f"Dataset split: {args.split}")
    print(f"Num samples: {len(dataset)}")

    if len(dataset) == 0:
        print("No samples found.")
        return

    indices = []

    if args.index is not None:
        if args.index < 0 or args.index >= len(dataset):
            raise IndexError(f"--index out of range: {args.index}, dataset size={len(dataset)}")
        indices = [args.index]
    elif args.random_n > 0:
        n = min(args.random_n, args.max_show, len(dataset))
        indices = random.sample(range(len(dataset)), n)
    else:
        n = min(args.max_show, len(dataset))
        indices = list(range(n))

    print(f"Visualizing indices: {indices}")

    for idx in indices:
        sample_info = dataset.samples[idx]
        visualize_sample(idx, sample_info, args)


if __name__ == "__main__":
    main()