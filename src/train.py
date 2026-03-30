import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader import HandGesturePointCloudDataset, CLASS_NAMES
from model_baseline import PointNetCls, PointNetLoss
from model_modified import PointNet2Cls


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, criterion, loader, device, model_type):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    per_class_correct = torch.zeros(len(CLASS_NAMES), dtype=torch.long)
    per_class_total = torch.zeros(len(CLASS_NAMES), dtype=torch.long)

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)

        if model_type == "baseline":
            # PointNet baseline expects (B, 3, N)
            points = points.transpose(2, 1)
            logits, trans_feat = model(points)
        else:
            # PointNet++ style modified model expects (B, N, 3)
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

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)

    class_acc = {}
    for i, name in enumerate(CLASS_NAMES):
        denom = max(int(per_class_total[i].item()), 1)
        class_acc[name] = float(per_class_correct[i].item()) / denom

    return {
        "loss": avg_loss,
        "acc": avg_acc,
        "class_acc": class_acc,
        "num_samples": total_samples,
    }


def train_one_epoch(model, criterion, optimizer, loader, device, model_type):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        if model_type == "baseline":
            # PointNet baseline expects (B, 3, N)
            points = points.transpose(2, 1)
            logits, trans_feat = model(points)
        else:
            # PointNet++ style modified model expects (B, N, 3)
            logits = model(points)
            trans_feat = None

        loss = criterion(logits, labels, trans_feat)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--save_dir", type=str, default="runs/task1_pointnet")
    parser.add_argument("--image_h", type=int, default=256)
    parser.add_argument("--image_w", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50, help="Total number of epochs to train to")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "modified"])
    parser.add_argument("--feature_transform", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--save_every", type=int, default=0, help="Save epoch checkpoint every N epochs, 0 disables")

    # test / eval only
    parser.add_argument("--test_only", action="store_true", help="Only run evaluation, do not train")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for test_only mode")
    parser.add_argument(
        "--eval_split",
        type=str,
        default="val",
        choices=["train", "val", "all"],
        help="Dataset split to evaluate in test_only mode"
    )

    return parser.parse_args()


def build_model(args, device):
    if args.model == "modified":
        model = PointNet2Cls(num_classes=len(CLASS_NAMES))
    else:
        model = PointNetCls(
            k=len(CLASS_NAMES),
            feature_transform=args.feature_transform,
            channel=3,
        )
    return model.to(device)


def load_checkpoint_for_eval(model, ckpt_path, device, expected_model_type=None):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)

    old_args = checkpoint.get("args", {})
    old_model_type = old_args.get("model", None)

    if expected_model_type is not None and old_model_type is not None and old_model_type != expected_model_type:
        raise ValueError(
            f"Checkpoint model type ({old_model_type}) does not match current --model ({expected_model_type})"
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def run_test_only(args, device):
    print("Running in test_only mode...")

    dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split=args.eval_split,
        val_ratio=args.val_ratio,
        image_size=(args.image_w, args.image_h),
        num_points=args.num_points,
        seed=args.seed,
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

    model = build_model(args, device)
    criterion = PointNetLoss(mat_diff_loss_scale=0.001).to(device)

    ckpt_path = args.ckpt if args.ckpt is not None else args.resume
    if ckpt_path is None:
        raise ValueError("In --test_only mode, you must provide --ckpt (or --resume) to load a checkpoint.")

    checkpoint = load_checkpoint_for_eval(
        model=model,
        ckpt_path=ckpt_path,
        device=device,
        expected_model_type=args.model,
    )

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Using device: {device}")
    print(f"Eval split: {args.eval_split}")
    print(f"Samples: {len(dataset)}")
    print(f"Trainable params: {count_parameters(model):,}")

    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    if "best_val_acc" in checkpoint:
        print(f"Checkpoint best_val_acc: {checkpoint['best_val_acc']:.4f}")

    metrics = evaluate(model, criterion, loader, device, args.model)

    print("Evaluation finished.")
    print(json.dumps(metrics, indent=2))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    out_path = save_dir / f"test_metrics_{args.eval_split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved test metrics to: {out_path}")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    if args.test_only:
        run_test_only(args, device)
        return

    train_dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split="train",
        val_ratio=args.val_ratio,
        image_size=(args.image_w, args.image_h),
        num_points=args.num_points,
        seed=args.seed,
        augment=True,
    )
    val_dataset = HandGesturePointCloudDataset(
        root_dir=args.root_dir,
        split="val",
        val_ratio=args.val_ratio,
        image_size=(args.image_w, args.image_h),
        num_points=args.num_points,
        seed=args.seed,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = build_model(args, device)
    criterion = PointNetLoss(mat_diff_loss_scale=0.001).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    print(f"Using device: {device}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Trainable params: {count_parameters(model):,}")

    start_epoch = 1
    best_val_acc = -1.0
    history = []

    # Resume support
    if args.resume is not None:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=device)

        old_args = checkpoint.get("args", {})
        old_model_type = old_args.get("model", None)
        if old_model_type is not None and old_model_type != args.model:
            raise ValueError(
                f"Checkpoint model type ({old_model_type}) does not match current --model ({args.model})"
            )

        model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_acc = checkpoint.get("best_val_acc", -1.0)
        history = checkpoint.get("history", [])

        print(f"Resumed from checkpoint: {ckpt_path}")
        print(f"Starting from epoch: {start_epoch}")
        print(f"Best val acc so far: {best_val_acc:.4f}")

    # If resume checkpoint already reached or exceeded target epochs
    if start_epoch > args.epochs:
        print(f"Checkpoint is already at epoch {start_epoch - 1}, which is >= target epochs {args.epochs}.")
        final_val = evaluate(model, criterion, val_loader, device, args.model)
        print("Training skipped.")
        print(json.dumps(final_val, indent=2))
        return

    for epoch in range(start_epoch, args.epochs + 1):
        start_t = time.time()

        train_loss, train_acc = train_one_epoch(
            model, criterion, optimizer, train_loader, device, args.model
        )
        val_metrics = evaluate(
            model, criterion, val_loader, device, args.model
        )
        scheduler.step()

        epoch_time = time.time() - start_t
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "epoch_time_sec": epoch_time,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"time={epoch_time:.2f}s"
        )

        # Save best checkpoint first
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            best_ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "class_names": CLASS_NAMES,
                "args": vars(args),
                "val_class_acc": val_metrics["class_acc"],
                "history": history,
            }
            torch.save(best_ckpt, save_dir / "best_model.pth")
            print(f"Saved best checkpoint to {save_dir / 'best_model.pth'}")

        # Save latest checkpoint every epoch
        last_ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "class_names": CLASS_NAMES,
            "args": vars(args),
            "history": history,
        }
        torch.save(last_ckpt, save_dir / "last_model.pth")

        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(last_ckpt, save_dir / f"epoch_{epoch:03d}.pth")

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    final_val = evaluate(model, criterion, val_loader, device, args.model)
    with open(save_dir / "final_val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_val, f, indent=2)

    print("Training finished.")
    print(json.dumps(final_val, indent=2))


if __name__ == "__main__":
    main()