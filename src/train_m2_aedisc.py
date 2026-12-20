import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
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


class ConvDiscriminator(nn.Module):
    """
    Scratch convolutional discriminator (Slide 32 architecture, ~2.76M params):
    64x64x3 -> 32x32x64 -> 16x16x128 -> 8x8x256 -> 4x4x512 -> flatten(8192) -> Linear(1).
    Outputs raw logits (use BCEWithLogitsLoss; sigmoid gives P(real)).
    """
    def __init__(self, use_spectral_norm: bool = True):
        super().__init__()

        def conv_block(cin, cout, use_bn=False):
            conv = nn.Conv2d(cin, cout, kernel_size=4, stride=2, padding=1, bias=not use_bn)
            if use_spectral_norm:
                conv = spectral_norm(conv)
            layers = [conv]
            if use_bn and not use_spectral_norm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.features = nn.Sequential(
            *conv_block(3, 64, use_bn=False),
            *conv_block(64, 128, use_bn=True),
            *conv_block(128, 256, use_bn=True),
            *conv_block(256, 512, use_bn=True),
        )
        fc = nn.Linear(512 * 4 * 4, 1)
        if use_spectral_norm:
            fc = spectral_norm(fc)
        self.head = fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.head(h).squeeze(1)


@torch.no_grad()
def evaluate_val_mse(ae: nn.Module, val_loader: DataLoader, device) -> float:
    ae.eval()
    sq_sum, n_px = 0.0, 0
    for (x_u8,) in val_loader:
        x = x_u8.to(device, non_blocking=True).float() / 255.0
        recon, _ = ae(x)
        sq_sum += F.mse_loss(recon, x, reduction="sum").item()
        n_px += x.numel()
    return sq_sum / n_px


def main():
    parser = argparse.ArgumentParser(description="Milestone 2 Step 4: Alternating AE + Discriminator training.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--status-tag", type=str, default="stable", choices=["stable", "failed"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-ae", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--lambda-adv", type=float, default=0.005)
    parser.add_argument("--real-label", type=float, default=0.9)
    parser.add_argument("--spectral-norm", action="store_true")
    parser.add_argument("--warm-start-ckpt", type=Path, default=None)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--member", type=str, default="Ahmed Mohamed (ahmma587-jpg)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_json = args.results_dir / "runs" / f"{args.run_id}.json"
    run_ckpt_dir = args.ckpt_dir / args.run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt_path = run_ckpt_dir / "best.pt"

    if run_json.exists() and final_ckpt_path.exists():
        print(f"[{args.run_id}] Already completed -> skipping.")
        return

    data = np.load(args.data_npz)
    X_train = torch.from_numpy(data["X_train"]).permute(0, 3, 1, 2).contiguous()
    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).contiguous()

    train_loader = DataLoader(TensorDataset(X_train), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_val), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    ae = ConvAutoencoder(latent_dim=args.latent_dim).to(device)
    warm_started = False
    if args.warm_start_ckpt is not None and args.warm_start_ckpt.exists():
        w_ckpt = torch.load(args.warm_start_ckpt, map_location=device, weights_only=False)
        ae.load_state_dict(w_ckpt["model_state_dict"])
        warm_started = True
        print(f"[{args.run_id}] Warm-started AE from {args.warm_start_ckpt}")

    disc = ConvDiscriminator(use_spectral_norm=args.spectral_norm).to(device)

    opt_ae = torch.optim.Adam(ae.parameters(), lr=args.lr_ae, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()

    history = {
        "epoch": [],
        "d_loss": [],
        "g_recon_mse": [],
        "g_adv_loss": [],
        "g_total_loss": [],
        "p_real": [],
        "p_fake": [],
        "val_mse": [],
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    commit_hash = get_git_commit_hash()
    gpu_name = get_gpu_name()
    ae_params = count_parameters(ae)
    disc_params = count_parameters(disc)

    print(
        f"=== Starting {args.run_id} ({args.status_tag}) | ep={args.epochs} | lr_ae={args.lr_ae} | lr_d={args.lr_d} "
        f"| lambda={args.lambda_adv} | SN={args.spectral_norm} | real_lbl={args.real_label} "
        f"| AE={ae_params:,} | D={disc_params:,} ==="
    )

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        ae.train()
        disc.train()

        d_loss_sum, g_rec_sum, g_adv_sum, g_tot_sum = 0.0, 0.0, 0.0, 0.0
        p_real_sum, p_fake_sum, n_batches = 0.0, 0.0, 0

        for (x_u8,) in train_loader:
            x_real = x_u8.to(device, non_blocking=True).float() / 255.0
            # Identical horizontal flip augmentation as M1/M2
            flip_mask = torch.rand(x_real.size(0), device=device) < 0.5
            if flip_mask.any():
                x_real[flip_mask] = torch.flip(x_real[flip_mask], dims=[3])

            x_real_m11 = x_real * 2.0 - 1.0
            bs = x_real.size(0)
            y_real = torch.full((bs,), args.real_label, device=device)
            y_fake = torch.zeros((bs,), device=device)
            y_ones = torch.ones((bs,), device=device)

            # ---- Turn 1: Update Discriminator (AE detached) ----
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                x_fake_det, _ = ae(x_real)
            x_fake_det_m11 = x_fake_det * 2.0 - 1.0

            logits_real = disc(x_real_m11)
            logits_fake_det = disc(x_fake_det_m11)
            loss_d = 0.5 * (bce(logits_real, y_real) + bce(logits_fake_det, y_fake))
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()

            # ---- Turn 2: Update Encoder + Decoder (D weights frozen) ----
            for p in disc.parameters():
                p.requires_grad_(False)
            opt_ae.zero_grad(set_to_none=True)

            x_fake, _ = ae(x_real)
            x_fake_m11 = x_fake * 2.0 - 1.0
            recon_mse = F.mse_loss(x_fake, x_real)
            logits_fake = disc(x_fake_m11)
            adv_loss = bce(logits_fake, y_ones)
            loss_g = recon_mse + args.lambda_adv * adv_loss
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 5.0)
            opt_ae.step()

            for p in disc.parameters():
                p.requires_grad_(True)

            with torch.no_grad():
                p_real_sum += torch.sigmoid(logits_real).mean().item()
                p_fake_sum += torch.sigmoid(logits_fake_det).mean().item()
            d_loss_sum += loss_d.item()
            g_rec_sum += recon_mse.item()
            g_adv_sum += adv_loss.item()
            g_tot_sum += loss_g.item()
            n_batches += 1

        val_mse = evaluate_val_mse(ae, val_loader, device)
        d_l = d_loss_sum / n_batches
        g_r = g_rec_sum / n_batches
        g_a = g_adv_sum / n_batches
        g_t = g_tot_sum / n_batches
        pr = p_real_sum / n_batches
        pf = p_fake_sum / n_batches

        history["epoch"].append(ep)
        history["d_loss"].append(round(d_l, 5))
        history["g_recon_mse"].append(round(g_r, 6))
        history["g_adv_loss"].append(round(g_a, 5))
        history["g_total_loss"].append(round(g_t, 6))
        history["p_real"].append(round(pr, 4))
        history["p_fake"].append(round(pf, 4))
        history["val_mse"].append(round(val_mse, 6))

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Ep {ep:2d}/{args.epochs} | D_loss={d_l:.4f} | P(real)={pr:.3f} | P(fake)={pf:.3f} | "
                f"G_adv={g_a:.3f} | VAL_MSE={val_mse:.6f} | time={time.perf_counter()-t0:.1f}s"
            )

    total_sec = time.perf_counter() - t0
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    # Discard Discriminator after training; save Encoder + Decoder checkpoint (Slide 31)
    torch.save(
        {
            "model_state_dict": ae.state_dict(),
            "latent_dim": args.latent_dim,
            "epoch": args.epochs,
            "val_mse": history["val_mse"][-1],
            "run_id": args.run_id,
            "status_tag": args.status_tag,
        },
        final_ckpt_path,
    )

    record = {
        "run_id": args.run_id,
        "task": "m2_ae_discriminator",
        "status": args.status_tag,
        "member": args.member,
        "commit_hash": commit_hash,
        "gpu": gpu_name,
        "config": {
            "latent_dim": args.latent_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_ae": args.lr_ae,
            "lr_d": args.lr_d,
            "betas": [args.beta1, 0.999],
            "recon_loss": "MSE (pixel [0,1])",
            "adv_loss": "BCEWithLogitsLoss (non-saturating, no pretrained loss)",
            "lambda_adv": args.lambda_adv,
            "real_label": args.real_label,
            "spectral_norm": args.spectral_norm,
            "warm_started_from_m1_ae": warm_started,
            "seed": args.seed,
        },
        "ae_parameters": ae_params,
        "discriminator_parameters": disc_params,
        "training_time_sec": round(total_sec, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "metrics": {
            "final_d_loss": history["d_loss"][-1],
            "final_g_adv_loss": history["g_adv_loss"][-1],
            "final_p_real": history["p_real"][-1],
            "final_p_fake": history["p_fake"][-1],
            "final_val_mse": history["val_mse"][-1],
            "best_val_mse": min(history["val_mse"]),
        },
        "history": history,
    }
    save_run_record(run_json, record)

    ckpt_hash = sha256_file(final_ckpt_path)
    upsert_checkpoint_manifest(
        args.results_dir / "checkpoints.csv",
        {
            "run_id": args.run_id,
            "model_type": f"m2_aedisc_{args.status_tag}",
            "drive_path": str(final_ckpt_path),
            "sha256": ckpt_hash,
            "val_metric_name": "final_val_mse",
            "val_metric_value": f"{history['val_mse'][-1]:.6f}",
            "commit_hash": commit_hash,
        },
    )
    print(f"DONE {args.run_id} ({args.status_tag}) | Final VAL MSE: {history['val_mse'][-1]:.6f} | P(real)={history['p_real'][-1]:.3f}, P(fake)={history['p_fake'][-1]:.3f} | Time: {total_sec:.1f}s\n")


if __name__ == "__main__":
    main()
