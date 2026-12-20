import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
import torchmetrics
from torchmetrics.image.fid import FrechetInceptionDistance

from m2_models import build_m2_classifier
from models import ConvAutoencoder
from train_m2_cls import preprocess_m2_batch
from utils import get_git_commit_hash, get_gpu_name, save_run_record, set_seed

CLASS_NAMES = [
    "0: black grouse",
    "1: wallaby",
    "2: grey whale",
    "3: Yorkshire terrier",
    "4: wire-haired fox terrier",
    "5: beach wagon",
    "6: fur coat",
    "7: snowmobile",
    "8: vending machine",
    "9: trifle",
]


@torch.no_grad()
def encode_images(model, X_u8_nhwc: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    zs = []
    for i in range(0, len(X_u8_nhwc), batch_size):
        x = torch.from_numpy(X_u8_nhwc[i : i + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        z = model.encoder(x)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


@torch.no_grad()
def decode_latents_u8(model, Z: np.ndarray, device, batch_size: int = 128) -> torch.Tensor:
    """Decode latent vectors -> uint8 tensor (N, 3, 64, 64) on CPU."""
    model.eval()
    outs = []
    for i in range(0, len(Z), batch_size):
        z = torch.from_numpy(Z[i : i + batch_size].astype(np.float32)).to(device)
        recon = model.decoder(z).clamp(0.0, 1.0)
        u8 = (recon * 255.0).round().to(torch.uint8).cpu()
        outs.append(u8)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_val_recon_mse(model, X_val_nhwc: np.ndarray, device, batch_size: int = 128) -> float:
    model.eval()
    sq_sum, total_px = 0.0, 0
    for i in range(0, len(X_val_nhwc), batch_size):
        x = torch.from_numpy(X_val_nhwc[i : i + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        recon, _ = model(x)
        sq_sum += F.mse_loss(recon, x, reduction="sum").item()
        total_px += x.numel()
    return sq_sum / total_px


def fit_ledoit_wolf_cholesky(Z: np.ndarray):
    """Fit Ledoit-Wolf shrinkage Gaussian (mu, Sigma = L L^T) for reliable sampling in 256-D."""
    lw = LedoitWolf(assume_centered=False).fit(Z)
    mu = lw.location_.astype(np.float64)
    cov = lw.covariance_.astype(np.float64)
    D = cov.shape[0]
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(D))
    return mu, L, float(lw.shrinkage_)


def sample_gaussian(mu: np.ndarray, L: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    eps = rng.standard_normal((n, len(mu)))
    return (mu + eps @ L.T).astype(np.float32)


@torch.no_grad()
def compute_fid_score(real_u8_nchw: torch.Tensor, fake_u8_nchw: torch.Tensor, device, batch_size: int = 128) -> float:
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for i in range(0, len(real_u8_nchw), batch_size):
        fid.update(real_u8_nchw[i : i + batch_size].to(device, non_blocking=True), real=True)
    for i in range(0, len(fake_u8_nchw), batch_size):
        fid.update(fake_u8_nchw[i : i + batch_size].to(device, non_blocking=True), real=False)
    score = float(fid.compute().item())
    del fid
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return score


@torch.no_grad()
def compute_classifier_agreement(cls_model, fake_u8_nchw: torch.Tensor, req_labels: np.ndarray, device, batch_size: int = 128):
    cls_model.eval()
    preds = []
    use_amp = torch.cuda.is_available()
    for i in range(0, len(fake_u8_nchw), batch_size):
        x = preprocess_m2_batch(fake_u8_nchw[i : i + batch_size], device, augment=False)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = cls_model(x)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    overall = float((y_pred == req_labels).mean())
    per_class = {}
    for c in range(10):
        mask = req_labels == c
        per_class[CLASS_NAMES[c]] = round(float((y_pred[mask] == c).mean()), 4)
    return overall, per_class, y_pred


@torch.no_grad()
def nearest_train_copy_check(fake_u8_nchw: torch.Tensor, train_u8_nchw: torch.Tensor, device, batch_size: int = 100):
    """Exact nearest real TRAIN image in pixel RMSE ([0, 1] scale)."""
    train_flat = (train_u8_nchw.to(device).float() / 255.0).flatten(1)  # (11274, 12288)
    dim_sqrt = math.sqrt(train_flat.shape[1])
    min_dists, min_idxs = [], []
    for i in range(0, len(fake_u8_nchw), batch_size):
        gen_flat = (fake_u8_nchw[i : i + batch_size].to(device).float() / 255.0).flatten(1)
        dists = torch.cdist(gen_flat, train_flat, p=2) / dim_sqrt
        d_val, idx = dists.min(dim=1)
        min_dists.append(d_val.cpu().numpy())
        min_idxs.append(idx.cpu().numpy())
    del train_flat
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(min_dists), np.concatenate(min_idxs)


def plot_64_vs_64(n01_u8: torch.Tensor, gauss_u8: torch.Tensor, out_path: Path):
    """Required Figure 3: 64 N(0,I) samples alongside 64 fitted-Gaussian samples."""
    def make_grid(imgs_u8):
        imgs = imgs_u8[:64].permute(0, 2, 3, 1).numpy()
        pad = 2
        grid = np.ones((8 * 64 + 7 * pad, 8 * 64 + 7 * pad, 3), dtype=np.uint8) * 255
        for k in range(64):
            r, c = divmod(k, 8)
            y0, x0 = r * (64 + pad), c * (64 + pad)
            grid[y0 : y0 + 64, x0 : x0 + 64] = imgs[k]
        return grid

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8))
    axes[0].imshow(make_grid(n01_u8))
    axes[0].set_title("64 Decoded Samples from N(0, I)\n(Off-Manifold Noise & Smudges)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(make_grid(gauss_u8))
    axes[1].set_title("64 Decoded Samples from Fitted Gaussian\n(Ledoit-Wolf on TRAIN Codes, z = μ + Lε)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    plt.suptitle("Milestone 2 — Figure 3: Decoded Samples from N(0, I) vs. Fitted Gaussian (Plain AE: ae_run3_lat256)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_class_samples(cond_u8: torch.Tensor, req_labels: np.ndarray, pred_labels: np.ndarray, out_path: Path, n_per_class: int = 8):
    fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.35, 10 * 1.35))
    for c in range(10):
        idxs = np.where(req_labels == c)[0][:n_per_class]
        for col, idx in enumerate(idxs):
            ax = axes[c, col]
            img = cond_u8[idx].permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.axis("off")
            matched = (pred_labels[idx] == c)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#16A34A" if matched else "#DC2626")
                sp.set_linewidth(1.5)
            if col == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=8.8, loc="left", pad=2, fontweight="bold")
    plt.suptitle("Milestone 2 — Step 3: Class-Conditional Samples from Plain AE (Ledoit-Wolf per Class)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_copy_check(gen_10_u8: torch.Tensor, train_u8_nchw: torch.Tensor, nn_dists: np.ndarray, nn_idxs: np.ndarray, out_path: Path):
    """Display 10 generated images (1 per class) next to their exact nearest TRAIN image."""
    fig, axes = plt.subplots(4, 5, figsize=(11.5, 9.2))
    for k in range(10):
        block = k // 5
        col = k % 5
        r_gen = block * 2
        r_real = block * 2 + 1

        ax_g = axes[r_gen, col]
        ax_r = axes[r_real, col]
        ax_g.imshow(gen_10_u8[k].permute(1, 2, 0).numpy())
        ax_r.imshow(train_u8_nchw[nn_idxs[k]].permute(1, 2, 0).numpy())
        ax_g.set_title(f"{CLASS_NAMES[k].split(': ')[1]}\n(Generated)", fontsize=8.8, fontweight="bold", color="#1B365D")
        ax_r.set_title(f"Nearest TRAIN\n(RMSE={nn_dists[k]:.3f})", fontsize=8.5, color="#334E68")
        ax_g.axis("off")
        ax_r.axis("off")

    plt.suptitle("Milestone 2 — Step 3 Copy Check: Generated Samples vs. Nearest Real TRAIN Image (Plain AE)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Milestone 2 Step 3: Gaussian sampling & evaluation on Plain AE.")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--ae-ckpt", type=Path, required=True)
    parser.add_argument("--best-cls-ckpt", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset (TRAIN and VAL only — never touches TEST!)
    data = np.load(args.data_npz)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val = data["X_val"]
    train_u8_nchw = torch.from_numpy(X_train).permute(0, 3, 1, 2).contiguous()

    # 2. Load chosen Milestone 1 Autoencoder (ae_run3_lat256)
    ae_ckpt = torch.load(args.ae_ckpt, map_location=device, weights_only=False)
    latent_dim = ae_ckpt["latent_dim"]
    ae = ConvAutoencoder(latent_dim=latent_dim).to(device)
    ae.load_state_dict(ae_ckpt["model_state_dict"])
    ae.eval()

    val_mse = eval_val_recon_mse(ae, X_val, device)
    print(f"Loaded AE (latent_dim={latent_dim}) | Verified VAL pixel MSE = {val_mse:.6f}")

    # 3. Encode all TRAIN images once (no augmentation)
    Z_train = encode_images(ae, X_train, device)
    print(f"Encoded TRAIN codes: {Z_train.shape} | global mean range=[{Z_train.mean(0).min():.2f}, {Z_train.mean(0).max():.2f}] | std range=[{Z_train.std(0).min():.2f}, {Z_train.std(0).max():.2f}]")

    # 4. Fit Global Ledoit-Wolf Gaussian & generate 5,000 samples (+ 5,000 from N(0, I))
    mu_glob, L_glob, shrink_glob = fit_ledoit_wolf_cholesky(Z_train)
    Z_n01_5000 = rng.standard_normal((5000, latent_dim)).astype(np.float32)
    Z_glob_5000 = sample_gaussian(mu_glob, L_glob, 5000, rng)

    imgs_n01_5000 = decode_latents_u8(ae, Z_n01_5000, device)
    imgs_glob_5000 = decode_latents_u8(ae, Z_glob_5000, device)

    # Plot required Figure 3 (64 N(0,I) vs 64 Fitted Gaussian)
    plot_64_vs_64(imgs_n01_5000, imgs_glob_5000, fig_dir / "m2_fig3_n01_vs_gaussian.png")
    print("Saved m2_fig3_n01_vs_gaussian.png")

    # 5. Fit Per-Class Ledoit-Wolf Gaussians (TRAIN only) & generate 5,000 images (500 per class)
    class_shrinkages = {}
    Z_cond_list, req_labels_list = [], []
    for c in range(10):
        Zc = Z_train[y_train == c]
        mu_c, L_c, sh_c = fit_ledoit_wolf_cholesky(Zc)
        class_shrinkages[CLASS_NAMES[c]] = round(sh_c, 5)
        Z_cond_list.append(sample_gaussian(mu_c, L_c, 500, rng))
        req_labels_list.append(np.full(500, c, dtype=np.int64))

    Z_cond_5000 = np.concatenate(Z_cond_list, axis=0)
    req_labels_5000 = np.concatenate(req_labels_list, axis=0)
    imgs_cond_5000 = decode_latents_u8(ae, Z_cond_5000, device)
    print(f"Generated 5,000 class-conditional samples (500/class) | mean per-class Ledoit-Wolf shrinkage = {np.mean(list(class_shrinkages.values())):.4f}")

    # 6. Compute FID (5,000 generated vs. 11,274 TRAIN) using torchmetrics (torch-fidelity Inception-v3)
    print("Computing FID scores (5,000 generated vs. 11,274 TRAIN)...")
    fid_n01 = compute_fid_score(train_u8_nchw, imgs_n01_5000, device)
    fid_glob = compute_fid_score(train_u8_nchw, imgs_glob_5000, device)
    fid_cond = compute_fid_score(train_u8_nchw, imgs_cond_5000, device)
    print(f"FID -> N(0,I): {fid_n01:.2f} | Global Gaussian: {fid_glob:.2f} | Class-Conditional Gaussian: {fid_cond:.2f}")

    # 7. Classifier Agreement using Best Step 2 Classifier
    cls_ckpt = torch.load(args.best_cls_ckpt, map_location=device, weights_only=False)
    cls_model = build_m2_classifier(cls_ckpt["arch"], num_classes=10, dropout=cls_ckpt.get("dropout")).to(device)
    cls_model.load_state_dict(cls_ckpt["model_state_dict"])
    cls_model.eval()

    overall_agree, per_cls_agree, pred_labels_5000 = compute_classifier_agreement(
        cls_model, imgs_cond_5000, req_labels_5000, device
    )
    print(f"Classifier Agreement (Best Step 2 SmallResNet): {overall_agree*100:.2f}%")

    # Save class-conditional samples figure
    plot_class_samples(imgs_cond_5000, req_labels_5000, pred_labels_5000, fig_dir / "m2_fig4a_ae_class_samples.png")

    # 8. Copy Check (exact nearest TRAIN neighbor in pixel RMSE over 500 samples + plot 10 samples)
    sub_idxs = np.concatenate([np.arange(c * 500, c * 500 + 50) for c in range(10)])
    nn_dists_500, nn_idxs_500 = nearest_train_copy_check(imgs_cond_5000[sub_idxs], train_u8_nchw, device)
    # Pick 1 sample per class (first of each 50-sample block) for Copy Check figure
    first_per_cls = np.arange(0, 500, 50)
    plot_copy_check(
        imgs_cond_5000[sub_idxs[first_per_cls]],
        train_u8_nchw,
        nn_dists_500[first_per_cls],
        nn_idxs_500[first_per_cls],
        fig_dir / "m2_fig6a_ae_copy_check.png",
    )

    elapsed = time.perf_counter() - t0
    ae_m1_rec = json.loads((args.results_dir / "runs" / "ae_run3_lat256.json").read_text(encoding="utf-8"))

    record = {
        "run_id": "m2_s3_ae_generation",
        "task": "m2_generation_plain_ae",
        "generator": "ae_run3_lat256",
        "member": "Ahmed Mohamed (ahmma587-jpg)",
        "commit_hash": get_git_commit_hash(),
        "gpu": get_gpu_name(),
        "config": {
            "latent_dim": int(latent_dim),
            "covariance_method": "Ledoit-Wolf shrinkage (sklearn.covariance.LedoitWolf)",
            "fid_library": f"torchmetrics=={torchmetrics.__version__} (FrechetInceptionDistance, feature=2048, torch-fidelity Inception-v3)",
            "num_generated_for_fid": 5000,
            "num_real_train": int(len(X_train)),
            "best_classifier_ckpt": str(args.best_cls_ckpt),
            "seed": args.seed,
        },
        "global_shrinkage": round(shrink_glob, 5),
        "per_class_shrinkage": class_shrinkages,
        "ae_training_time_sec": ae_m1_rec["training_time_sec"],
        "eval_time_sec": round(elapsed, 2),
        "metrics": {
            "val_recon_mse_0_1": round(val_mse, 6),
            "fid_n01_5000": round(fid_n01, 2),
            "fid_global_gaussian_5000": round(fid_glob, 2),
            "fid_class_cond_5000": round(fid_cond, 2),
            "classifier_agreement_overall": round(overall_agree, 5),
            "classifier_agreement_per_class": per_cls_agree,
            "copy_check_500_rmse_min": round(float(nn_dists_500.min()), 4),
            "copy_check_500_rmse_median": round(float(np.median(nn_dists_500)), 4),
            "copy_check_500_rmse_mean": round(float(nn_dists_500.mean()), 4),
        },
    }
    save_run_record(args.results_dir / "runs" / "m2_s3_ae_generation.json", record)

    print("\n=== STEP 3 COMPLETE (PLAIN AE GENERATION SUMMARY) ===")
    print(f"VAL Recon MSE ([0,1])          : {val_mse:.6f}")
    print(f"FID — N(0, I) (5,000)          : {fid_n01:.2f}")
    print(f"FID — Global Gaussian (5,000)  : {fid_glob:.2f}")
    print(f"FID — Class-Cond Gauss (5,000) : {fid_cond:.2f}")
    print(f"Classifier Agreement (5,000)   : {overall_agree*100:.2f}%")
    print(f"Copy Check RMSE (min/med/mean) : {nn_dists_500.min():.4f} / {np.median(nn_dists_500):.4f} / {nn_dists_500.mean():.4f}")
    print("\nPer-class Classifier Agreement:")
    for cname, ag in per_cls_agree.items():
        print(f"  {cname:28s}: {ag*100:5.1f}%")
    print(f"\nElapsed: {elapsed:.1f}s | Saved JSON + 3 figures!")


if __name__ == "__main__":
    main()
