import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchmetrics

from m2_generate_ae import (
    CLASS_NAMES,
    compute_classifier_agreement,
    compute_fid_score,
    decode_latents_u8,
    encode_images,
    eval_val_recon_mse,
    fit_ledoit_wolf_cholesky,
    nearest_train_copy_check,
    sample_gaussian,
)
from m2_models import build_m2_classifier
from models import ConvAutoencoder
from utils import get_git_commit_hash, get_gpu_name, save_run_record, set_seed


def plot_aedisc_class_samples(cond_u8: torch.Tensor, req_labels: np.ndarray, pred_labels: np.ndarray, out_path: Path, n_per_class: int = 8):
    fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.35, 10 * 1.35))
    for c in range(10):
        idxs = np.where(req_labels == c)[0][:n_per_class]
        for col, idx in enumerate(idxs):
            ax = axes[c, col]
            ax.imshow(cond_u8[idx].permute(1, 2, 0).numpy())
            ax.axis("off")
            matched = (pred_labels[idx] == c)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#16A34A" if matched else "#DC2626")
                sp.set_linewidth(1.5)
            if col == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=8.8, loc="left", pad=2, fontweight="bold")
    plt.suptitle("Milestone 2 — Figure 4b: Class-Conditional Samples from AE + Discriminator (Ledoit-Wolf per Class)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_val_rebuilds_side_by_side(ae_plain, ae_disc, X_val_nhwc: np.ndarray, y_val: np.ndarray, device, out_path: Path):
    """Required Figure 5: Same VAL images rebuilt by Plain AE vs AE + Discriminator (1 per class)."""
    ae_plain.eval()
    ae_disc.eval()

    picked = [int(np.where(y_val == c)[0][0]) for c in range(10)]
    x_orig = torch.from_numpy(X_val_nhwc[picked]).permute(0, 3, 1, 2).float().to(device) / 255.0
    rec_plain, _ = ae_plain(x_orig)
    rec_disc, _ = ae_disc(x_orig)

    orig_np = X_val_nhwc[picked]
    plain_np = (rec_plain.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    disc_np = (rec_disc.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)

    # 2 side-by-side blocks of 5 classes each -> 5 rows x 6 cols (clean compact layout)
    fig, axes = plt.subplots(5, 6, figsize=(11.5, 9.6))
    col_titles = ["Original VAL", "Plain AE", "AE + Disc", "Original VAL", "Plain AE", "AE + Disc"]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold", color="#1B365D", pad=6)

    for r in range(5):
        for side in range(2):
            cls_i = r + side * 5
            base_c = side * 3
            axes[r, base_c].imshow(orig_np[cls_i])
            axes[r, base_c + 1].imshow(plain_np[cls_i])
            axes[r, base_c + 2].imshow(disc_np[cls_i])

            axes[r, base_c].set_ylabel(CLASS_NAMES[cls_i], fontsize=8.8, fontweight="bold", rotation=0, labelpad=58, va="center")
            for k in range(3):
                axes[r, base_c + k].set_xticks([])
                axes[r, base_c + k].set_yticks([])

    plt.suptitle("Milestone 2 — Figure 5: VAL Image Reconstructions — Original vs. Plain AE vs. AE + Discriminator", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_aedisc_copy_check(gen_10_u8: torch.Tensor, train_u8_nchw: torch.Tensor, nn_dists: np.ndarray, nn_idxs: np.ndarray, out_path: Path):
    fig, axes = plt.subplots(4, 5, figsize=(11.5, 9.2))
    for k in range(10):
        block, col = divmod(k, 5)
        ax_g, ax_r = axes[block * 2, col], axes[block * 2 + 1, col]
        ax_g.imshow(gen_10_u8[k].permute(1, 2, 0).numpy())
        ax_r.imshow(train_u8_nchw[nn_idxs[k]].permute(1, 2, 0).numpy())
        ax_g.set_title(f"{CLASS_NAMES[k].split(': ')[1]}\n(AE + Disc)", fontsize=8.8, fontweight="bold", color="#1B365D")
        ax_r.set_title(f"Nearest TRAIN\n(RMSE={nn_dists[k]:.3f})", fontsize=8.5, color="#334E68")
        ax_g.axis("off")
        ax_r.axis("off")
    plt.suptitle("Milestone 2 — Figure 6b Copy Check: AE + Discriminator Samples vs. Nearest Real TRAIN Image", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_disc_training_curves(stable_rec: dict, failed_rec: dict, out_path: Path):
    """Required Figure 7: Loss & P(real) curves for both Stable and Failed runs."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    # Row 0: Stable Run
    hs = stable_rec["history"]
    axes[0, 0].plot(hs["epoch"], hs["d_loss"], lw=2.2, color="#1B365D", label="Discriminator Loss")
    axes[0, 0].plot(hs["epoch"], hs["g_adv_loss"], lw=2.2, color="#EA580C", label="Generator Adv. Loss")
    axes[0, 0].set_title("Stable Run (SN + Label Smoothing 0.9, λ=0.005) — Losses", fontsize=10.5, fontweight="bold", color="#065F46")
    axes[0, 0].set_ylabel("BCE Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].plot(hs["epoch"], hs["p_real"], lw=2.2, color="#059669", label="P(real) on Real TRAIN")
    axes[0, 1].plot(hs["epoch"], hs["p_fake"], lw=2.2, color="#DC2626", label="P(real) on Decoder Rebuilds")
    axes[0, 1].axhline(0.5, color="#64748B", ls="--", lw=1.3, label="Ideal Equilibrium (0.5)")
    axes[0, 1].set_title("Stable Run — Discriminator Probabilities P(real)", fontsize=10.5, fontweight="bold", color="#065F46")
    axes[0, 1].set_ylabel("P(real)")
    axes[0, 1].set_ylim(-0.02, 1.02)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=9)

    # Row 1: Failed Run (Early Dominance)
    hf = failed_rec["history"]
    axes[1, 0].plot(hf["epoch"], hf["d_loss"], lw=2.2, color="#1B365D", label="Discriminator Loss → 0")
    axes[1, 0].plot(hf["epoch"], hf["g_adv_loss"], lw=2.2, color="#EA580C", label="Generator Adv. Loss (exploding)")
    axes[1, 0].set_title("Failed Run (Unstabilized: lr_d=1e-3, λ=0.05) — Early Dominance", fontsize=10.5, fontweight="bold", color="#991B1B")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("BCE Loss")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=9)

    axes[1, 1].plot(hf["epoch"], hf["p_real"], lw=2.2, color="#059669", label="P(real) on Real TRAIN")
    axes[1, 1].plot(hf["epoch"], hf["p_fake"], lw=2.2, color="#DC2626", label="P(real) on Decoder Rebuilds")
    axes[1, 1].axhline(0.5, color="#64748B", ls="--", lw=1.3, label="Ideal Equilibrium (0.5)")
    axes[1, 1].set_title("Failed Run — Discriminator Saturation (No Signal for Decoder)", fontsize=10.5, fontweight="bold", color="#991B1B")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("P(real)")
    axes[1, 1].set_ylim(-0.02, 1.02)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    plt.suptitle("Milestone 2 — Figure 7: AE + Discriminator Training Dynamics (Stable Run vs. Failed Early-Dominance Run)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate AE + Discriminator and build Table 2.3 + Figures 4b, 5, 6b, 7.")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--plain-ae-ckpt", type=Path, required=True)
    parser.add_argument("--disc-ae-ckpt", type=Path, required=True)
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

    data = np.load(args.data_npz)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    train_u8_nchw = torch.from_numpy(X_train).permute(0, 3, 1, 2).contiguous()

    # Load Plain AE & Stable AE+Disc
    plain_ckpt = torch.load(args.plain_ae_ckpt, map_location=device, weights_only=False)
    ae_plain = ConvAutoencoder(latent_dim=plain_ckpt["latent_dim"]).to(device)
    ae_plain.load_state_dict(plain_ckpt["model_state_dict"])
    ae_plain.eval()

    disc_ckpt = torch.load(args.disc_ae_ckpt, map_location=device, weights_only=False)
    latent_dim = disc_ckpt["latent_dim"]
    ae_disc = ConvAutoencoder(latent_dim=latent_dim).to(device)
    ae_disc.load_state_dict(disc_ckpt["model_state_dict"])
    ae_disc.eval()

    val_mse_disc = eval_val_recon_mse(ae_disc, X_val, device)

    # Figure 5: Side-by-side VAL reconstructions
    plot_val_rebuilds_side_by_side(ae_plain, ae_disc, X_val, y_val, device, fig_dir / "m2_fig5_val_rebuilds_comparison.png")

    # Refit Ledoit-Wolf Gaussians on NEW encoder's TRAIN codes (Slide 34)
    Z_train_new = encode_images(ae_disc, X_train, device)
    mu_g, L_g, sh_g = fit_ledoit_wolf_cholesky(Z_train_new)
    imgs_glob_5000 = decode_latents_u8(ae_disc, sample_gaussian(mu_g, L_g, 5000, rng), device)

    Z_cond_list, req_list, cls_sh = [], [], {}
    for c in range(10):
        mu_c, L_c, sh_c = fit_ledoit_wolf_cholesky(Z_train_new[y_train == c])
        cls_sh[CLASS_NAMES[c]] = round(sh_c, 5)
        Z_cond_list.append(sample_gaussian(mu_c, L_c, 500, rng))
        req_list.append(np.full(500, c, dtype=np.int64))
    Z_cond_5000 = np.concatenate(Z_cond_list, axis=0)
    req_labels_5000 = np.concatenate(req_list, axis=0)
    imgs_cond_5000 = decode_latents_u8(ae_disc, Z_cond_5000, device)

    print("Computing FID (5,000 generated vs. 11,274 TRAIN) for AE + Discriminator...")
    fid_glob = compute_fid_score(train_u8_nchw, imgs_glob_5000, device)
    fid_cond = compute_fid_score(train_u8_nchw, imgs_cond_5000, device)

    # Classifier Agreement using same Best Step 2 Classifier
    cls_ckpt = torch.load(args.best_cls_ckpt, map_location=device, weights_only=False)
    cls_model = build_m2_classifier(cls_ckpt["arch"], num_classes=10, dropout=cls_ckpt.get("dropout")).to(device)
    cls_model.load_state_dict(cls_ckpt["model_state_dict"])
    cls_model.eval()

    overall_agree, per_cls_agree, pred_labels_5000 = compute_classifier_agreement(
        cls_model, imgs_cond_5000, req_labels_5000, device
    )

    # Figure 4b: Class samples from AE + Discriminator
    plot_aedisc_class_samples(imgs_cond_5000, req_labels_5000, pred_labels_5000, fig_dir / "m2_fig4b_aedisc_class_samples.png")

    # Figure 6b: Copy Check
    sub_idxs = np.concatenate([np.arange(c * 500, c * 500 + 50) for c in range(10)])
    nn_dists_500, nn_idxs_500 = nearest_train_copy_check(imgs_cond_5000[sub_idxs], train_u8_nchw, device)
    first_per_cls = np.arange(0, 500, 50)
    plot_aedisc_copy_check(
        imgs_cond_5000[sub_idxs[first_per_cls]],
        train_u8_nchw,
        nn_dists_500[first_per_cls],
        nn_idxs_500[first_per_cls],
        fig_dir / "m2_fig6b_aedisc_copy_check.png",
    )

    # Figure 7: Stable vs Failed loss/P(real) curves
    stable_rec = json.loads((args.results_dir / "runs" / "m2_s4_aedisc_stable.json").read_text(encoding="utf-8"))
    failed_rec = json.loads((args.results_dir / "runs" / "m2_s4_aedisc_fail_dom.json").read_text(encoding="utf-8"))
    plot_disc_training_curves(stable_rec, failed_rec, fig_dir / "m2_fig7_disc_loss_curves.png")

    # Save Step 4 generation evaluation record
    s3_rec = json.loads((args.results_dir / "runs" / "m2_s3_ae_generation.json").read_text(encoding="utf-8"))
    s4_eval_rec = {
        "run_id": "m2_s4_aedisc_generation",
        "task": "m2_generation_ae_discriminator",
        "generator": "m2_s4_aedisc_stable",
        "member": "Ahmed Mohamed (ahmma587-jpg)",
        "commit_hash": get_git_commit_hash(),
        "gpu": get_gpu_name(),
        "config": {
            "latent_dim": int(latent_dim),
            "covariance_method": "Ledoit-Wolf shrinkage (refitted on new encoder TRAIN codes)",
            "fid_library": f"torchmetrics=={torchmetrics.__version__} (FrechetInceptionDistance, feature=2048)",
            "num_generated_for_fid": 5000,
            "seed": args.seed,
        },
        "global_shrinkage": round(sh_g, 5),
        "per_class_shrinkage": cls_sh,
        "training_time_sec": round(s3_rec["ae_training_time_sec"] + stable_rec["training_time_sec"], 2),
        "disc_finetune_time_sec": stable_rec["training_time_sec"],
        "eval_time_sec": round(time.perf_counter() - t0, 2),
        "metrics": {
            "val_recon_mse_0_1": round(val_mse_disc, 6),
            "fid_global_gaussian_5000": round(fid_glob, 2),
            "fid_class_cond_5000": round(fid_cond, 2),
            "classifier_agreement_overall": round(overall_agree, 5),
            "classifier_agreement_per_class": per_cls_agree,
            "copy_check_500_rmse_min": round(float(nn_dists_500.min()), 4),
            "copy_check_500_rmse_median": round(float(np.median(nn_dists_500)), 4),
            "copy_check_500_rmse_mean": round(float(nn_dists_500.mean()), 4),
        },
    }
    save_run_record(args.results_dir / "runs" / "m2_s4_aedisc_generation.json", s4_eval_rec)

    # Build Table 2.3 (Slide 39)
    plain_fid = s3_rec["metrics"]["fid_class_cond_5000"]
    winner_gen = "AE + Discriminator" if fid_cond < plain_fid else "Plain Autoencoder"
    t23_rows = [
        {
            "generator": "Plain Autoencoder (ae_run3_lat256)",
            "fid_class_cond_5000": plain_fid,
            "fid_global_5000": s3_rec["metrics"]["fid_global_gaussian_5000"],
            "classifier_agreement": s3_rec["metrics"]["classifier_agreement_overall"],
            "val_recon_mse_0_1": s3_rec["metrics"]["val_recon_mse_0_1"],
            "training_time_sec": s3_rec["ae_training_time_sec"],
            "selected_for_step5": "YES (lower FID)" if winner_gen == "Plain Autoencoder" else "",
        },
        {
            "generator": "AE + Discriminator (m2_s4_aedisc_stable)",
            "fid_class_cond_5000": round(fid_cond, 2),
            "fid_global_5000": round(fid_glob, 2),
            "classifier_agreement": round(overall_agree, 5),
            "val_recon_mse_0_1": round(val_mse_disc, 6),
            "training_time_sec": round(s3_rec["ae_training_time_sec"] + stable_rec["training_time_sec"], 2),
            "selected_for_step5": "YES (lower FID)" if winner_gen == "AE + Discriminator" else "",
        },
    ]
    with open(args.results_dir / "table_2_3_generation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t23_rows[0].keys()))
        w.writeheader()
        w.writerows(t23_rows)

    print("\n=== TABLE 2.3: PLAIN AE VS. AE + DISCRIMINATOR (5,000 GENERATED IMAGES) ===")
    print(f"{'Generator':40s} | {'FID(Cond)':>9s} | {'FID(Glob)':>9s} | {'Cls Agree':>9s} | {'VAL MSE':>10s} | {'Time(s)':>7s} | {'Step 5'}")
    print("-" * 112)
    for r in t23_rows:
        print(
            f"{r['generator']:40s} | {r['fid_class_cond_5000']:9.2f} | {r['fid_global_5000']:9.2f} | "
            f"{r['classifier_agreement']*100:8.2f}% | {r['val_recon_mse_0_1']:10.6f} | {r['training_time_sec']:7.1f} | {r['selected_for_step5']}"
        )
    print(f"\n>>> LOWER FID GENERATOR SELECTED FOR STEP 5: {winner_gen} <<<")
    print("Per-class Classifier Agreement (AE + Disc):")
    for cname, ag in per_cls_agree.items():
        print(f"  {cname:28s}: {ag*100:5.1f}%")


if __name__ == "__main__":
    main()
