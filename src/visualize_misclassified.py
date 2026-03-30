import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader import HandGesturePointCloudDataset, CLASS_NAMES
from model_baseline import PointNetCls
from model_modified import PointNet2Cls


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--model", type=str, default=None, choices=["baseline", "modified"],
                        help="Model type. If omitted, try reading from checkpoint args.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--image_h", type=int, default=None)
    parser.add_argument("--image_w", type=int, default=None)
    parser.add_argument("--num_points", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--feature_transform", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max_show", type=int, default=20, help="Maximum number of misclassified samples to visualize")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional directory to save figures instead of / in addition to showing")
    parser.add_argument("--no_show", action="store_true", help="Do not pop up windows, only save figures if save_dir is provided")
    return parser.parse_args()


def build_model(model_type, num_classes, feature_transform, device):
    if model_type == "modified":
        model = PointNet2Cls(num_classes=num_classes)
    else:
        model = PointNetCls(
            k=num_classes,
            feature_transform=feature_transform,
            channel=3,
        )
    return model.to(device)


def load_checkpoint(ckpt_path, device):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    return checkpoint


def resolve_runtime_args(user_args, checkpoint):
    ckpt_args = checkpoint.get("args", {})

    model_type = user_args.model if user_args.model is not None else ckpt_args.get("model", "modified")
    image_h = user_args.image_h if user_args.image_h is not None else ckpt_args.get("image_h", 256)
    image_w = user_args.image_w if user_args.image_w is not None else ckpt_args.get("image_w", 256)
    num_points = user_args.num_points if user_args.num_points is not None else ckpt_args.get("num_points", 1024)
    val_ratio = user_args.val_ratio if user_args.val_ratio is not None else ckpt_args.get("val_ratio", 0.2)
    seed = user_args.seed if user_args.seed is not None else ckpt_args.get("seed", 42)

    # baseline only
    feature_transform = user_args.feature_transform
    if not feature_transform:
        feature_transform = ckpt_args.get("feature_transform", False)

    return {
        "model_type": model_type,
        "image_h": image_h,
        "image_w": image_w,
        "num_points": num_points,
        "val_ratio": val_ratio,
        "seed": seed,
        "feature_transform": feature_transform,
    }


@torch.no_grad()
def collect_misclassified(model, loader, dataset, device, model_type, max_show):
    model.eval()

    misclassified = []
    global_index = 0
    total = 0
    correct = 0

    for points, labels in loader:
        batch_size = points.shape[0]
        points = points.to(device)
        labels = labels.to(device)

        if model_type == "baseline":
            logits, _ = model(points.transpose(2, 1))
        else:
            logits = model(points)

        preds = logits.argmax(dim=1)

        total += batch_size
        correct += (preds == labels).sum().item()

        points_cpu = points.detach().cpu().numpy()
        labels_cpu = labels.detach().cpu().numpy()
        preds_cpu = preds.detach().cpu().numpy()

        for i in range(batch_size):
            if preds_cpu[i] != labels_cpu[i]:
                sample_info = dataset.samples[global_index + i]
                misclassified.append({
                    "dataset_index": global_index + i,
                    "points": points_cpu[i],  # (N,3)
                    "gt_id": int(labels_cpu[i]),
                    "pred_id": int(preds_cpu[i]),
                    "gt_name": CLASS_NAMES[int(labels_cpu[i])],
                    "pred_name": CLASS_NAMES[int(preds_cpu[i])],
                    "depth_path": sample_info.get("depth", "N/A"),
                })

                if len(misclassified) >= max_show:
                    acc = correct / max(total, 1)
                    return misclassified, acc, total

        global_index += batch_size

    acc = correct / max(total, 1)
    return misclassified, acc, total


def visualize_one(sample, save_dir=None, do_show=True):
    points = sample["points"]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    ax.scatter(x, y, z, s=4)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    title = (
        f"idx={sample['dataset_index']} | "
        f"GT={sample['gt_name']} | "
        f"Pred={sample['pred_name']}"
    )
    ax.set_title(title)

    subtitle = f"path: {sample['depth_path']}"
    fig.text(0.01, 0.01, subtitle, fontsize=9)

    # keep shape visually balanced
    max_range = np.array([
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min(),
    ]).max() / 2.0

    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            f"mis_idx{sample['dataset_index']:05d}"
            f"_gt-{sample['gt_name']}"
            f"_pred-{sample['pred_name']}.png"
        )
        fig.savefig(save_dir / filename, dpi=150, bbox_inches="tight")

    if do_show:
        plt.show()
    else:
        plt.close(fig)


def main():
    args = parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    checkpoint = load_checkpoint(args.ckpt, device)
    cfg = resolve_runtime_args(args, checkpoint)

    model = build_model(
        model_type=cfg["model_type"],
        num_classes=len(CLASS_NAMES),
        feature_transform=cfg["feature_transform"],
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split=args.split,
        val_ratio=cfg["val_ratio"],
        image_size=(cfg["image_w"], cfg["image_h"]),
        num_points=cfg["num_points"],
        seed=cfg["seed"],
        augment=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    print(f"Using device: {device}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Model type: {cfg['model_type']}")
    print(f"Split: {args.split}")
    print(f"Samples: {len(dataset)}")

    misclassified, acc, total_seen = collect_misclassified(
        model=model,
        loader=loader,
        dataset=dataset,
        device=device,
        model_type=cfg["model_type"],
        max_show=args.max_show,
    )

    print(f"Accuracy on split '{args.split}': {acc:.4f}")
    print(f"Collected misclassified samples: {len(misclassified)} / up to {args.max_show}")

    if len(misclassified) == 0:
        print("No misclassified samples found.")
        return

    print("\nMisclassified samples:")
    for i, sample in enumerate(misclassified, start=1):
        print(
            f"[{i:03d}] "
            f"idx={sample['dataset_index']} | "
            f"GT={sample['gt_name']} | "
            f"Pred={sample['pred_name']} | "
            f"path={sample['depth_path']}"
        )

    for sample in misclassified:
        visualize_one(
            sample,
            save_dir=args.save_dir,
            do_show=(not args.no_show),
        )


if __name__ == "__main__":
    main()