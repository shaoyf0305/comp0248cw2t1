import argparse
import json

import torch
from torch.utils.data import DataLoader

from dataloader import HandGesturePointCloudDataset, CLASS_NAMES
from model_baseline import PointNetCls, PointNetLoss
from model_modified import PointNet2Cls


@torch.no_grad()
def evaluate(model, criterion, loader, device, type):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    per_class_correct = torch.zeros(len(CLASS_NAMES), dtype=torch.long)
    per_class_total = torch.zeros(len(CLASS_NAMES), dtype=torch.long)

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)

        if type == "baseline":
            points = points.transpose(2, 1)
            logits, trans_feat = model(points)
        else:
            logits = model(points)
            trans_feat = None

        loss = criterion(logits, labels, trans_feat)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        for c in range(len(CLASS_NAMES)):
            mask = labels == c
            per_class_total[c] += mask.sum().cpu()
            per_class_correct[c] += ((preds == labels) & mask).sum().cpu()

    class_acc = {}
    for i, name in enumerate(CLASS_NAMES):
        denom = max(int(per_class_total[i].item()), 1)
        class_acc[name] = float(per_class_correct[i].item()) / denom

    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
        "class_acc": class_acc,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--image_h", type=int, default=256)
    parser.add_argument("--image_w", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    ckpt = torch.load(args.checkpoint, map_location=device)
    feature_transform = ckpt.get("args", {}).get("feature_transform", False)

    dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split=args.split,
        val_ratio=args.val_ratio,
        image_size=(args.image_w, args.image_h),
        num_points=args.num_points,
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if args.model == 'modified':
        model = PointNet2Cls(num_classes=10)
    else:
        model = PointNetCls(k=len(CLASS_NAMES), feature_transform=args.feature_transform, channel=3).to(device)    
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = PointNetLoss()

    metrics = evaluate(model, criterion, loader, device, args.model)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
