import argparse
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


CLASS_NAMES = [
    "call", "dislike", "like", "ok", "one",
    "palm", "peace", "rock", "stop", "three"
]
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def parse_class_id_from_path(path: str) -> int:
    parts = Path(path).parts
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


def load_depth(depth_path: str, image_size):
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


def kmeans_1d(values: np.ndarray, k: int = 3, max_iter: int = 50, seed: int = 42):
    assert values.ndim == 1
    if len(values) == 0:
        raise ValueError("Empty values in kmeans_1d")

    if k == 3:
        centers = np.array([
            np.quantile(values, 0.2),
            np.quantile(values, 0.5),
            np.quantile(values, 0.8),
        ], dtype=np.float32)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(values), size=k, replace=False)
        centers = values[idx].astype(np.float32)

    for _ in range(max_iter):
        dists = np.abs(values[:, None] - centers[None, :])
        labels = np.argmin(dists, axis=1)

        new_centers = centers.copy()
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                new_centers[i] = values[mask].mean()

        if np.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers

    order = np.argsort(centers)
    centers = centers[order]
    remap = np.zeros_like(order)
    remap[order] = np.arange(k)
    labels = remap[labels]
    return centers, labels


def build_cluster_map(depth: np.ndarray, eps: float, seed: int = 42):
    valid = depth > eps
    z = depth[valid]

    cluster_map = np.full(depth.shape, fill_value=-1, dtype=np.int32)
    if len(z) == 0:
        return valid, None, None, cluster_map

    centers, labels = kmeans_1d(z, k=3, seed=seed)
    cluster_map[valid] = labels
    return valid, z, centers, cluster_map


def make_cluster_rgb(cluster_map: np.ndarray):
    """
    -1: black
     0: red
     1: green
     2: blue
    """
    h, w = cluster_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    rgb[cluster_map == 0] = np.array([1.0, 0.2, 0.2], dtype=np.float32)
    rgb[cluster_map == 1] = np.array([0.2, 1.0, 0.2], dtype=np.float32)
    rgb[cluster_map == 2] = np.array([0.2, 0.4, 1.0], dtype=np.float32)
    return rgb


def visualize_one(item: dict, image_size, eps: float, save_dir=None, do_show=True, seed: int = 42):
    path = item["path"]
    class_name = item.get("class_name", "unknown")
    is_two_layer = item.get("is_two_layer", False)
    reason = item.get("reason", "")
    depth_gap = item.get("depth_gap", None)
    noise_ratio = item.get("noise_ratio", None)
    hand_ratio = item.get("hand_ratio", None)
    background_ratio = item.get("background_ratio", None)

    depth = load_depth(path, image_size=image_size)
    valid, z, centers, cluster_map = build_cluster_map(depth, eps=eps, seed=seed)
    cluster_rgb = make_cluster_rgb(cluster_map)

    fig = plt.figure(figsize=(16, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    im1 = ax1.imshow(depth, cmap="viridis")
    ax1.set_title("Normalized depth")
    ax1.axis("off")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(valid, cmap="gray")
    ax2.set_title(f"Valid mask (pixels={int(valid.sum())})")
    ax2.axis("off")

    ax3 = fig.add_subplot(2, 2, 3)
    if z is not None and len(z) > 0:
        ax3.hist(z, bins=80)
        if centers is not None:
            for c in centers:
                ax3.axvline(float(c), linestyle="--")
    ax3.set_title("Depth histogram + cluster centers")
    ax3.set_xlabel("depth")
    ax3.set_ylabel("count")

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(cluster_rgb)
    ax4.set_title("3-cluster depth map\nred=near, green=mid, blue=far")
    ax4.axis("off")

    flag = "TWO-LAYER" if is_two_layer else "NOT-TWO-LAYER"
    fig.suptitle(
        f"{flag} | class={class_name}\n"
        f"{path}\n"
        f"reason={reason} | gap={depth_gap} | noise={noise_ratio} | "
        f"hand_ratio={hand_ratio} | bg_ratio={background_ratio}",
        fontsize=11
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(path).stem
        prefix = "good" if is_two_layer else "bad"
        out_path = save_dir / f"{prefix}_{class_name}_{stem}.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight")

    if do_show:
        plt.show()
    else:
        plt.close(fig)


def sample_items(items, n, seed):
    if n <= 0 or len(items) == 0:
        return []
    n = min(n, len(items))
    rng = random.Random(seed)
    return rng.sample(items, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_json", type=str, required=True,
                        help="Path to per_sample_results.json from analyze_depth_two_layer_structure.py")
    parser.add_argument("--image_h", type=int, default=256)
    parser.add_argument("--image_w", type=int, default=256)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--show_good", type=int, default=8, help="How many two-layer samples to visualize")
    parser.add_argument("--show_bad", type=int, default=8, help="How many non-two-layer samples to visualize")
    parser.add_argument("--only_class", type=str, default=None, help="Optional class filter, e.g. rock")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--no_show", action="store_true")
    args = parser.parse_args()

    with open(args.analysis_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("analysis_json must be per_sample_results.json, i.e. a list of sample dicts.")

    items = data
    if args.only_class is not None:
        items = [x for x in items if x.get("class_name", "").lower() == args.only_class.lower()]

    good_items = [x for x in items if x.get("is_two_layer", False)]
    bad_items = [x for x in items if not x.get("is_two_layer", False)]

    print(f"Loaded items: {len(items)}")
    print(f"Two-layer: {len(good_items)}")
    print(f"Not-two-layer: {len(bad_items)}")

    chosen_good = sample_items(good_items, args.show_good, args.seed)
    chosen_bad = sample_items(bad_items, args.show_bad, args.seed + 1)

    image_size = (args.image_w, args.image_h)

    if len(chosen_good) > 0:
        print("\nShowing TWO-LAYER samples:")
        for item in chosen_good:
            print(f"  {item['class_name']} | {item['path']}")
            visualize_one(
                item=item,
                image_size=image_size,
                eps=args.eps,
                save_dir=args.save_dir,
                do_show=(not args.no_show),
                seed=args.seed,
            )

    if len(chosen_bad) > 0:
        print("\nShowing NOT-TWO-LAYER samples:")
        for item in chosen_bad:
            print(f"  {item['class_name']} | {item['path']}")
            visualize_one(
                item=item,
                image_size=image_size,
                eps=args.eps,
                save_dir=args.save_dir,
                do_show=(not args.no_show),
                seed=args.seed,
            )


if __name__ == "__main__":
    main()