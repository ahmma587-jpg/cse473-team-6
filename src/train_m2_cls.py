import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from m2_models import build_m2_classifier
from utils import (
    count_parameters,
    get_git_commit_hash,
    get_gpu_name,
    save_run_record,
    set_seed,
    sha256_file,
    upsert_checkpoint_manifest,
)


def preprocess_m2_batch(x_u8: torch.Tensor, device, augment: bool = False) -> torch.Tensor:
    """Identical augmentation to M1 (RandomHorizontalFlip), scaled symmetrically to [-1, 1]."""
    x = x_u8.to(device, non_blocking=True).float() / 255.0
    if augment:
        flip_mask = torch.rand(x.size(0), device=device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])
    return (x - 0.5) / 0.5


def build_optimizer(name: str, params, lr: float, weight_decay: float):
    if name == "sgd_nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    elif name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    elif name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
    elif name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def evaluate_val(model, loader, device, use_amp: bool = True):
    model.eval()
    loss_sum = 0.0
    preds, targets = [], []
    with torch.no_grad():
        for x_u8, y in loader:
            x = preprocess_m2_batch(x_u8, device, augment=False)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, reduction="sum")
            loss_sum += loss.item()
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    avg_loss = loss_sum / len(y_true)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, macro_f1


def main():
    parser = argparse.ArgumentParser(description="Milestone 2 scratch classifier trainer (VAL only; never touches TEST).")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--arch", type=str, required=True, choices=["resnet_small", "efficient_mbconv", "vit_small"])
    parser.add_argument("--regime", type=str, default="100pct", choices=["100pct", "10pct"])
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["sgd_nesterov", "rmsprop", "adam", "nadam", "adamw"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=89)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-npz", type=Path, default=Path("/content/m2_imagenet64.npz"))
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--member", type=str, default="Ahmed Mohamed (ahmma587-jpg)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    run_json_path = args.results_dir / "runs" / f"{args.run_id}.json"
    run_ckpt_dir = args.ckpt_dir / args.run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_ckpt_dir / "best.pt"
    last_ckpt_path = run_ckpt_dir / "last.pt"

    if run_json_path.exists() and best_ckpt_path.exists():
        print(f"[{args.run_id}] Already completed -> skipping (delete {run_json_path} to re-run).")
        return

    # Load TRAIN (100% or 10%) and VAL only
    data = np.load(args.data_npz)
    X_tr_np, y_tr_np = data["X_train"], data["y_train"]
    if args.regime == "10pct":
        idx = data["train_10pct_idx"]
        X_tr_np, y_tr_np = X_tr_np[idx], y_tr_np[idx]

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
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = build_m2_classifier(args.arch, num_classes=10, dropout=args.dropout).to(device)
    optimizer = build_optimizer(args.optimizer, model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int):
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        progress = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    global_step = 0
    epochs_done = 0
    total_train_sec = 0.0
    peak_gpu_mb = 0.0
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_step = 0
    no_improve_evals = 0
    stopped_early = False
    history = {"step": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    if last_ckpt_path.exists():
        print(f"[{args.run_id}] Resuming from {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        global_step = ckpt["global_step"]
        epochs_done = ckpt["epochs_done"]
        total_train_sec = ckpt["total_train_sec"]
        peak_gpu_mb = ckpt["peak_gpu_mb"]
        best_val_f1 = ckpt["best_val_f1"]
        best_val_acc = ckpt["best_val_acc"]
        best_step = ckpt["best_step"]
        no_improve_evals = ckpt["no_improve_evals"]
        history = ckpt["history"]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    commit_hash = get_git_commit_hash()
    gpu_name = get_gpu_name()
    n_params = count_parameters(model)

    print(
        f"=== Starting {args.run_id} | arch={args.arch} | opt={args.optimizer} | lr={args.lr} "
        f"| wd={args.weight_decay} | params={n_params:,} | max_steps={args.max_steps} | seed={args.seed} ==="
    )

    window_loss = 0.0
    window_correct = 0
    window_total = 0
    eval_count = len(history["step"])

    t_start = time.perf_counter()
    while global_step < args.max_steps and not stopped_early:
        model.train()
        for x_u8, y in train_loader:
            if global_step >= args.max_steps:
                break
            x = preprocess_m2_batch(x_u8, device, augment=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            bs = y.size(0)
            window_loss += loss.item() * bs
            window_correct += (logits.argmax(dim=1) == y).sum().item()
            window_total += bs

            if global_step % args.eval_every == 0 or global_step == args.max_steps:
                total_train_sec += time.perf_counter() - t_start
                tr_loss = window_loss / max(1, window_total)
                tr_acc = window_correct / max(1, window_total)
                window_loss, window_correct, window_total = 0.0, 0, 0

                val_loss, val_acc, val_f1 = evaluate_val(model, val_loader, device, use_amp=use_amp)
                eval_count += 1

                if torch.cuda.is_available():
                    peak_gpu_mb = max(peak_gpu_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))

                history["step"].append(global_step)
                history["train_loss"].append(round(tr_loss, 5))
                history["train_acc"].append(round(tr_acc, 5))
                history["val_loss"].append(round(val_loss, 5))
                history["val_acc"].append(round(val_acc, 5))
                history["val_macro_f1"].append(round(val_f1, 5))

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_step = global_step
                    no_improve_evals = 0
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "arch": args.arch,
                            "dropout": args.dropout,
                            "step": global_step,
                            "val_acc": best_val_acc,
                            "val_macro_f1": best_val_f1,
                            "seed": args.seed,
                        },
                        best_ckpt_path,
                    )
                else:
                    if global_step >= args.min_steps:
                        no_improve_evals += 1

                if eval_count % 10 == 0 or global_step == args.max_steps:
                    torch.save(
                        {
                            "global_step": global_step,
                            "epochs_done": epochs_done,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "total_train_sec": total_train_sec,
                            "peak_gpu_mb": peak_gpu_mb,
                            "best_val_f1": best_val_f1,
                            "best_val_acc": best_val_acc,
                            "best_step": best_step,
                            "no_improve_evals": no_improve_evals,
                            "history": history,
                        },
                        last_ckpt_path,
                    )

                if eval_count == 1 or eval_count % 5 == 0 or global_step == args.max_steps:
                    print(
                        f"Step {global_step:4d}/{args.max_steps} | tr_acc={tr_acc:.4f} | "
                        f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | best_f1={best_val_f1:.4f} | time={total_train_sec:.1f}s"
                    )

                if global_step >= args.min_steps and no_improve_evals >= args.patience:
                    print(f"[{args.run_id}] Early stopping triggered at step {global_step} (best_f1={best_val_f1:.4f} at step {best_step}).")
                    stopped_early = True
                    break

                model.train()
                t_start = time.perf_counter()
        epochs_done += 1

    # Steps required to reach 90% of own best VAL accuracy (needed for Step 2)
    target_90 = 0.90 * best_val_acc
    steps_to_90 = history["step"][-1]
    for st, va in zip(history["step"], history["val_acc"]):
        if va >= target_90:
            steps_to_90 = st
            break

    record = {
        "run_id": args.run_id,
        "task": "m2_classification",
        "arch": args.arch,
        "regime": args.regime,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "member": args.member,
        "commit_hash": commit_hash,
        "gpu": gpu_name,
        "config": {
            "optimizer": args.optimizer,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "eval_every": args.eval_every,
            "patience": args.patience,
            "min_steps": args.min_steps,
            "batch_size": args.batch_size,
            "augment": "RandomHorizontalFlip",
            "norm": "[-1, 1]",
            "seed": args.seed,
        },
        "trainable_parameters": n_params,
        "global_step": global_step,
        "stopped_early": stopped_early,
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "metrics": {
            "final_train_acc": history["train_acc"][-1],
            "final_val_acc": history["val_acc"][-1],
            "best_val_acc": round(best_val_acc, 5),
            "best_val_macro_f1": round(best_val_f1, 5),
            "best_step": best_step,
            "steps_to_90pct_best_val_acc": int(steps_to_90),
        },
        "history": history,
    }
    save_run_record(run_json_path, record)

    ckpt_hash = sha256_file(best_ckpt_path)
    upsert_checkpoint_manifest(
        args.results_dir / "checkpoints.csv",
        {
            "run_id": args.run_id,
            "model_type": f"m2_{args.arch}",
            "drive_path": str(best_ckpt_path),
            "sha256": ckpt_hash,
            "val_metric_name": "best_val_macro_f1",
            "val_metric_value": f"{best_val_f1:.5f}",
            "commit_hash": commit_hash,
        },
    )
    print(f"DONE {args.run_id} -> Best VAL F1: {best_val_f1:.4f} | Acc: {best_val_acc:.4f} | Steps to 90%: {steps_to_90} | Time: {total_train_sec:.1f}s
")


if __name__ == "__main__":
    main()
