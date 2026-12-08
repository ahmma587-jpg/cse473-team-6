import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from models import ConvAutoencoder, ConvEncoder
from utils import (
    count_parameters,
    get_git_commit_hash,
    get_gpu_name,
    save_run_record,
    set_seed,
    sha256_file,
    upsert_checkpoint_manifest,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class EncoderClassifier(nn.Module):
    def __init__(self, encoder: ConvEncoder, head: nn.Module, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            # Keep frozen encoder BatchNorm statistics fixed
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                z = self.encoder(x)
        else:
            z = self.encoder(x)
        return self.head(z)


def build_classifier(model_type: str, ae_ckpt_path: Path = None, num_classes: int = 10, device=None):
    """Build one of the 5 Step 4 classifiers."""
    if model_type in {"linear_probe", "mlp_probe", "finetune_ae"}:
        assert ae_ckpt_path is not None and Path(ae_ckpt_path).exists(), f"Missing AE checkpoint: {ae_ckpt_path}"
        ckpt = torch.load(ae_ckpt_path, map_location=device or "cpu", weights_only=False)
        latent_dim = ckpt["latent_dim"]
        ae = ConvAutoencoder(latent_dim=latent_dim)
        ae.load_state_dict(ckpt["model_state_dict"])
        encoder = ae.encoder

        if model_type == "linear_probe":
            head = nn.Linear(latent_dim, num_classes)
            return EncoderClassifier(encoder, head, freeze_encoder=True)
        elif model_type == "mlp_probe":
            head = nn.Sequential(
                nn.Linear(latent_dim, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )
            return EncoderClassifier(encoder, head, freeze_encoder=True)
        else:
            head = nn.Linear(latent_dim, num_classes)
            return EncoderClassifier(encoder, head, freeze_encoder=False)

    elif model_type == "scratch_cnn":
        encoder = ConvEncoder(latent_dim=256)
        head = nn.Linear(256, num_classes)
        return EncoderClassifier(encoder, head, freeze_encoder=False)

    elif model_type == "pretrained_resnet18":
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def preprocess_batch(x_u8: torch.Tensor, model_type: str, device, augment: bool = False) -> torch.Tensor:
    x = x_u8.to(device, non_blocking=True).float() / 255.0
    if augment:
        flip_mask = torch.rand(x.size(0), device=device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])
    if model_type == "pretrained_resnet18":
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


def evaluate_classifier(model, loader, model_type: str, device, use_amp: bool = False):
    model.eval()
    loss_sum = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x_u8, y in loader:
            x = preprocess_batch(x_u8, model_type, device, augment=False)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, reduction="sum")
            loss_sum += loss.item()
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = loss_sum / len(y_true)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, macro_f1


def main():
    parser = argparse.ArgumentParser(description="Train Step 4 classifiers (VAL selection only; never touches TEST).")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["linear_probe", "mlp_probe", "finetune_ae", "scratch_cnn", "pretrained_resnet18"],
    )
    parser.add_argument("--regime", type=str, required=True, choices=["100pct", "10pct"])
    parser.add_argument("--data-npz", type=Path, default=Path("/content/team6_imagenet64.npz"))
    parser.add_argument(
        "--ae-ckpt",
        type=Path,
        default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/ae/ae_run3_lat256/best.pt"),
    )
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/cls"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--member", type=str, default="Ahmed Mohamed (ahmma587-jpg)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available() and (args.model_type == "pretrained_resnet18")

    # Load TRAIN (100% or 10%) and VAL only
    data = np.load(args.data_npz)
    X_tr_np, y_tr_np = data["X_train"], data["y_train"]
    if args.regime == "10pct":
        idx = data["train_10pct_idx"]
        X_tr_np = X_tr_np[idx]
        y_tr_np = y_tr_np[idx]

    X_train = torch.from_numpy(X_tr_np).permute(0, 3, 1, 2).contiguous()
    y_train = torch.from_numpy(y_tr_np).long()
    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).contiguous()
    y_val = torch.from_numpy(data["y_val"]).long()

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = build_classifier(args.model_type, ae_ckpt_path=args.ae_ckpt, num_classes=10, device=device).to(device)

    # Set up differential learning rate for fine-tuned models when requested
    if args.model_type == "finetune_ae":
        b_lr = args.backbone_lr if args.backbone_lr is not None else 3e-4
        param_groups = [
            {"params": model.encoder.parameters(), "lr": b_lr},
            {"params": model.head.parameters(), "lr": args.lr},
        ]
    elif args.model_type == "pretrained_resnet18":
        b_lr = args.backbone_lr if args.backbone_lr is not None else 1e-4
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        param_groups = [
            {"params": backbone_params, "lr": b_lr},
            {"params": model.fc.parameters(), "lr": args.lr},
        ]
    else:
        b_lr = args.lr
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_ckpt_dir = args.ckpt_dir / args.run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_ckpt_dir / "last.pt"
    best_ckpt_path = run_ckpt_dir / "best.pt"
    run_json_path = args.results_dir / "runs" / f"{args.run_id}.json"

    start_epoch = 1
    global_step = 0
    total_train_sec = 0.0
    peak_gpu_mb = 0.0
    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    if last_ckpt_path.exists():
        print(f"[{args.run_id}] Resuming from checkpoint: {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        total_train_sec = ckpt["total_train_sec"]
        peak_gpu_mb = ckpt["peak_gpu_mb"]
        best_val_acc = ckpt["best_val_acc"]
        best_val_f1 = ckpt["best_val_f1"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    commit_hash = get_git_commit_hash()
    gpu_name = get_gpu_name()
    trainable_params = count_parameters(model)
    total_params = sum(p.numel() for p in model.parameters())

    print(
        f"=== Starting {args.run_id} | model={args.model_type} | regime={args.regime} ({len(X_train)} imgs) "
        f"| trainable={trainable_params:,}/{total_params:,} | device={gpu_name} ==="
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0

        for x_u8, y in train_loader:
            x = preprocess_batch(x_u8, args.model_type, device, augment=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            bs = y.size(0)
            loss_sum += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += bs

        scheduler.step()
        total_train_sec += time.perf_counter() - t0

        train_loss = loss_sum / total
        train_acc = correct / total
        val_loss, val_acc, val_f1 = evaluate_classifier(model, val_loader, args.model_type, device, use_amp=use_amp)

        if torch.cuda.is_available():
            session_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_gpu_mb = max(peak_gpu_mb, session_peak)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": args.model_type,
                    "regime": args.regime,
                    "ae_ckpt": str(args.ae_ckpt) if args.model_type in {"linear_probe", "mlp_probe", "finetune_ae"} else None,
                    "epoch": epoch,
                    "val_acc": best_val_acc,
                    "val_macro_f1": best_val_f1,
                },
                best_ckpt_path,
            )

        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "total_train_sec": total_train_sec,
                    "peak_gpu_mb": peak_gpu_mb,
                    "best_val_acc": best_val_acc,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                last_ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | tr_acc={train_acc:.4f} | "
                f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | best={best_val_acc:.4f} | time={total_train_sec:.1f}s"
            )

    record = {
        "run_id": args.run_id,
        "task": "classification",
        "model_type": args.model_type,
        "regime": args.regime,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "member": args.member,
        "commit_hash": commit_hash,
        "gpu": gpu_name,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "backbone_lr": b_lr,
            "weight_decay": args.weight_decay,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "augment": "RandomHorizontalFlip",
            "seed": args.seed,
        },
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "global_step": global_step,
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "metrics": {
            "final_train_acc": history["train_acc"][-1],
            "final_val_acc": history["val_acc"][-1],
            "best_val_acc": round(best_val_acc, 5),
            "best_val_macro_f1": round(best_val_f1, 5),
            "best_epoch": best_epoch,
        },
        "history": history,
    }
    save_run_record(run_json_path, record)

    ckpt_hash = sha256_file(best_ckpt_path)
    upsert_checkpoint_manifest(
        args.results_dir / "checkpoints.csv",
        {
            "run_id": args.run_id,
            "model_type": args.model_type,
            "drive_path": str(best_ckpt_path),
            "sha256": ckpt_hash,
            "val_metric_name": "best_val_acc",
            "val_metric_value": f"{best_val_acc:.5f}",
            "commit_hash": commit_hash,
        },
    )
    print(f"Saved -> {run_json_path} | Best VAL Acc: {best_val_acc:.4f} (F1: {best_val_f1:.4f})\n")


if __name__ == "__main__":
    main()
