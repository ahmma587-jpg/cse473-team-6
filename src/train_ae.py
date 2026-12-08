import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import ConvAutoencoder
from utils import (
    count_parameters,
    get_git_commit_hash,
    get_gpu_name,
    save_run_record,
    set_seed,
    sha256_file,
    upsert_checkpoint_manifest,
)


def evaluate_mse(model, loader, device):
    """Exact per-pixel MSE over clean VAL images scaled to [0, 1]."""
    model.eval()
    sq_err_sum = 0.0
    total_pixels = 0
    with torch.no_grad():
        for (x_u8,) in loader:
            x = x_u8.to(device, non_blocking=True).float() / 255.0
            recon, _ = model(x)
            sq_err_sum += F.mse_loss(recon, x, reduction="sum").item()
            total_pixels += x.numel()
    return sq_err_sum / total_pixels


def main():
    parser = argparse.ArgumentParser(description="Train Convolutional Autoencoder (Step 2).")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--data-npz", type=Path, default=Path("/content/team6_imagenet64.npz"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/ae"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--member", type=str, default="Ahmed Mohamed (ahmma587-jpg)")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--denoising", action="store_true")
    parser.add_argument("--noise-std", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data_npz)
    X_train = torch.from_numpy(data["X_train"]).permute(0, 3, 1, 2).contiguous()
    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).contiguous()

    train_loader = DataLoader(
        TensorDataset(X_train),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = ConvAutoencoder(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_ckpt_dir = args.ckpt_dir / args.run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_ckpt_dir / "last.pt"
    best_ckpt_path = run_ckpt_dir / "best.pt"
    run_json_path = args.results_dir / "runs" / f"{args.run_id}.json"

    start_epoch = 1
    global_step = 0
    total_train_sec = 0.0
    peak_gpu_mb = 0.0
    best_val_mse = float("inf")
    best_epoch = 0
    history = {"epoch": [], "train_mse": [], "val_mse": []}

    # Resume automatically if interrupted in a previous Colab session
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
        best_val_mse = ckpt["best_val_mse"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    commit_hash = get_git_commit_hash()
    gpu_name = get_gpu_name()
    num_params = count_parameters(model)

    print(
        f"=== Starting {args.run_id} | latent={args.latent_dim} | denoising={args.denoising} "
        f"| params={num_params:,} | device={gpu_name} ==="
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        sq_err_sum = 0.0
        total_pixels = 0

        for (x_u8,) in train_loader:
            clean_x = x_u8.to(device, non_blocking=True).float() / 255.0
            if args.denoising:
                inp_x = torch.clamp(clean_x + args.noise_std * torch.randn_like(clean_x), 0.0, 1.0)
            else:
                inp_x = clean_x

            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(inp_x)
            loss = F.mse_loss(recon, clean_x)
            loss.backward()
            optimizer.step()

            global_step += 1
            sq_err_sum += loss.item() * clean_x.numel()
            total_pixels += clean_x.numel()

        scheduler.step()
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        train_mse = sq_err_sum / total_pixels
        val_mse = evaluate_mse(model, val_loader, device)

        if torch.cuda.is_available():
            session_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_gpu_mb = max(peak_gpu_mb, session_peak)

        history["epoch"].append(epoch)
        history["train_mse"].append(round(train_mse, 6))
        history["val_mse"].append(round(val_mse, 6))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": args.latent_dim,
                    "denoising": args.denoising,
                    "epoch": epoch,
                    "val_mse": best_val_mse,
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
                    "best_val_mse": best_val_mse,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                last_ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_mse={train_mse:.5f} | "
                f"val_mse={val_mse:.5f} | best={best_val_mse:.5f} | time={total_train_sec:.1f}s"
            )

    record = {
        "run_id": args.run_id,
        "task": "autoencoder",
        "member": args.member,
        "commit_hash": commit_hash,
        "gpu": gpu_name,
        "config": {
            "latent_dim": args.latent_dim,
            "denoising": args.denoising,
            "noise_std": args.noise_std if args.denoising else 0.0,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "loss": "MSE_per_pixel_0_1",
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "seed": args.seed,
        },
        "num_parameters": num_params,
        "global_step": global_step,
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "metrics": {
            "final_train_mse": history["train_mse"][-1],
            "final_val_mse": history["val_mse"][-1],
            "best_val_mse": round(best_val_mse, 6),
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
            "model_type": "ConvAutoencoder",
            "drive_path": str(best_ckpt_path),
            "sha256": ckpt_hash,
            "val_metric_name": "best_val_mse",
            "val_metric_value": f"{best_val_mse:.6f}",
            "commit_hash": commit_hash,
        },
    )
    print(f"Saved run record -> {run_json_path} | Best VAL MSE: {best_val_mse:.6f}\n")


if __name__ == "__main__":
    main()
