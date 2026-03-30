import argparse
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


CLASS_NAMES = [
    "call", "dislike", "like", "ok", "one",
    "palm", "peace", "rock", "stop", "three"
]
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def parse_class_id_from_path(path: str) -> int:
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
    """
    Simple 1D k-means implementation.
    values: (N,)
    Returns:
        centers: (k,)
        labels: (N,)
    """
    assert values.ndim == 1
    n = len(values)
    if n == 0:
        raise ValueError("Empty input to kmeans_1d")

    rng = np.random.default_rng(seed)

    # Initialize centers from quantiles for stability
    if k == 3:
        centers = np.array([
            np.quantile(values, 0.2),
            np.quantile(values, 0.5),
            np.quantile(values, 0.8),
        ], dtype=np.float32)
    else:
        idx = rng.choice(n, size=k, replace=False)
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

    # sort by center depth
    order = np.argsort(centers)
    centers = centers[order]

    remap = np.zeros_like(order)
    remap[order] = np.arange(k)
    labels = remap[labels]

    return centers, labels


def analyze_depth_layers(
    depth: np.ndarray,
    eps: float = 1e-6,
    seed: int = 42,
    min_valid_pixels: int = 500,
    min_main_ratio: float = 0.10,
    min_gap: float = 0.06,
    max_noise_ratio: float = 0.25,
) -> Dict:
    """
    Analyze whether a depth image roughly exhibits:
    - two main depth layers
    - plus a smaller noise/outlier component

    Strategy:
    1. Keep valid depth pixels
    2. Run 1D k-means with k=3
    3. Treat the smallest cluster as noise candidate
    4. Check whether the remaining two clusters are both sufficiently large
       and well separated

    Returns a dictionary with metrics and a boolean 'is_two_layer'.
    """
    valid = depth > eps
    z = depth[valid]

    result = {
        "num_valid": int(z.size),
        "is_two_layer": False,
        "reason": "",
    }

    if z.size < min_valid_pixels:
        result["reason"] = f"too_few_valid_pixels(<{min_valid_pixels})"
        return result

    centers, labels = kmeans_1d(z, k=3, seed=seed)

    counts = np.array([(labels == i).sum() for i in range(3)], dtype=np.int64)
    ratios = counts / max(len(z), 1)

    # identify smallest cluster as noise candidate
    noise_idx = int(np.argmin(counts))
    main_indices = [i for i in range(3) if i != noise_idx]
    main_indices = sorted(main_indices, key=lambda i: centers[i])

    c0, c1 = main_indices
    hand_center = float(centers[c0])   # nearer cluster
    bg_center = float(centers[c1])     # farther cluster

    hand_ratio = float(ratios[c0])
    bg_ratio = float(ratios[c1])
    noise_ratio = float(ratios[noise_idx])
    depth_gap = float(bg_center - hand_center)

    # extra compactness stats
    hand_std = float(z[labels == c0].std()) if np.any(labels == c0) else 0.0
    bg_std = float(z[labels == c1].std()) if np.any(labels == c1) else 0.0
    noise_std = float(z[labels == noise_idx].std()) if np.any(labels == noise_idx) else 0.0

    # main decision rules
    cond_main_size = (hand_ratio >= min_main_ratio) and (bg_ratio >= min_main_ratio)
    cond_gap = depth_gap >= min_gap
    cond_noise = noise_ratio <= max_noise_ratio

    is_two_layer = cond_main_size and cond_gap and cond_noise

    result.update({
        "centers": [float(x) for x in centers],
        "counts": [int(x) for x in counts],
        "ratios": [float(x) for x in ratios],
        "noise_cluster_index": noise_idx,
        "hand_cluster_index": c0,
        "background_cluster_index": c1,
        "hand_center": hand_center,
        "background_center": bg_center,
        "depth_gap": depth_gap,
        "hand_ratio": hand_ratio,
        "background_ratio": bg_ratio,
        "noise_ratio": noise_ratio,
        "hand_std": hand_std,
        "background_std": bg_std,
        "noise_std": noise_std,
        "is_two_layer": bool(is_two_layer),
    })

    reasons = []
    if not cond_main_size:
        reasons.append("main_clusters_too_small")
    if not cond_gap:
        reasons.append("gap_too_small")
    if not cond_noise:
        reasons.append("noise_too_large")

    result["reason"] = "ok" if is_two_layer else "|".join(reasons)
    return result


def collect_depth_paths(root_dir: str) -> List[str]:
    pattern = os.path.join(root_dir, "**", "depth", "*.png")
    return sorted(glob.glob(pattern, recursive=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--image_h", type=int, default=256)
    parser.add_argument("--image_w", type=int, default=256)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_valid_pixels", type=int, default=500)
    parser.add_argument("--min_main_ratio", type=float, default=0.10)
    parser.add_argument("--min_gap", type=float, default=0.06)
    parser.add_argument("--max_noise_ratio", type=float, default=0.25)
    parser.add_argument("--save_dir", type=str, default="runs/depth_two_layer_analysis")
    parser.add_argument("--save_details", action="store_true", help="Save per-sample detailed json")
    parser.add_argument("--top_k_bad", type=int, default=30, help="Save top-k non-two-layer examples")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    depth_paths = collect_depth_paths(args.root_dir)
    print(f"Found {len(depth_paths)} depth images under {args.root_dir}")

    per_sample_results = []
    per_class_stats = {name: {"total": 0, "two_layer": 0} for name in CLASS_NAMES}

    for i, depth_path in enumerate(depth_paths, start=1):
        try:
            class_id = parse_class_id_from_path(depth_path)
            class_name = CLASS_NAMES[class_id]
        except Exception:
            class_name = "unknown"

        depth = load_depth(depth_path, image_size=(args.image_w, args.image_h))
        res = analyze_depth_layers(
            depth=depth,
            eps=args.eps,
            seed=args.seed,
            min_valid_pixels=args.min_valid_pixels,
            min_main_ratio=args.min_main_ratio,
            min_gap=args.min_gap,
            max_noise_ratio=args.max_noise_ratio,
        )

        item = {
            "path": depth_path,
            "class_name": class_name,
            **res,
        }
        per_sample_results.append(item)

        if class_name in per_class_stats:
            per_class_stats[class_name]["total"] += 1
            if res["is_two_layer"]:
                per_class_stats[class_name]["two_layer"] += 1

        if i % 200 == 0 or i == len(depth_paths):
            print(f"[{i}/{len(depth_paths)}] processed")

    total = len(per_sample_results)
    num_two_layer = sum(int(x["is_two_layer"]) for x in per_sample_results)
    ratio_two_layer = num_two_layer / max(total, 1)

    per_class_summary = {}
    for cls, stats in per_class_stats.items():
        total_c = stats["total"]
        good_c = stats["two_layer"]
        per_class_summary[cls] = {
            "total": total_c,
            "two_layer": good_c,
            "two_layer_ratio": good_c / max(total_c, 1),
        }

    # hardest negatives: prioritize big noise or tiny gap
    not_two_layer = [x for x in per_sample_results if not x["is_two_layer"]]
    not_two_layer_sorted = sorted(
        not_two_layer,
        key=lambda x: (x.get("depth_gap", 0.0), -x.get("noise_ratio", 0.0))
    )
    top_bad = not_two_layer_sorted[:args.top_k_bad]

    summary = {
        "root_dir": args.root_dir,
        "num_samples": total,
        "num_two_layer": num_two_layer,
        "two_layer_ratio": ratio_two_layer,
        "criteria": {
            "min_valid_pixels": args.min_valid_pixels,
            "min_main_ratio": args.min_main_ratio,
            "min_gap": args.min_gap,
            "max_noise_ratio": args.max_noise_ratio,
        },
        "per_class_summary": per_class_summary,
        "top_bad_examples": [
            {
                "path": x["path"],
                "class_name": x["class_name"],
                "reason": x["reason"],
                "depth_gap": x.get("depth_gap", None),
                "noise_ratio": x.get("noise_ratio", None),
                "hand_ratio": x.get("hand_ratio", None),
                "background_ratio": x.get("background_ratio", None),
                "centers": x.get("centers", None),
            }
            for x in top_bad
        ],
    }

    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.save_details:
        with open(save_dir / "per_sample_results.json", "w", encoding="utf-8") as f:
            json.dump(per_sample_results, f, indent=2)

    # also save a short text report
    with open(save_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Root dir: {args.root_dir}\n")
        f.write(f"Num samples: {total}\n")
        f.write(f"Num two-layer: {num_two_layer}\n")
        f.write(f"Two-layer ratio: {ratio_two_layer:.4f}\n\n")

        f.write("Criteria:\n")
        f.write(f"  min_valid_pixels = {args.min_valid_pixels}\n")
        f.write(f"  min_main_ratio   = {args.min_main_ratio}\n")
        f.write(f"  min_gap          = {args.min_gap}\n")
        f.write(f"  max_noise_ratio  = {args.max_noise_ratio}\n\n")

        f.write("Per-class summary:\n")
        for cls, stats in per_class_summary.items():
            f.write(
                f"  {cls:8s} total={stats['total']:4d} "
                f"two_layer={stats['two_layer']:4d} "
                f"ratio={stats['two_layer_ratio']:.4f}\n"
            )

        f.write("\nTop bad examples:\n")
        for i, x in enumerate(summary["top_bad_examples"], start=1):
            f.write(
                f"[{i:02d}] {x['class_name']} | {x['reason']} | "
                f"gap={x['depth_gap']} | noise={x['noise_ratio']} | path={x['path']}\n"
            )

    print("\nDone.")
    print(f"Summary saved to: {save_dir / 'summary.json'}")
    print(f"Text report saved to: {save_dir / 'summary.txt'}")
    print(f"Two-layer ratio: {ratio_two_layer:.4f} ({num_two_layer}/{total})")


if __name__ == "__main__":
    main()