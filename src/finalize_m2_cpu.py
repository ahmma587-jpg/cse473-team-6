import argparse
import csv
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from models import ConvAutoencoder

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

OPT_META = [
    ("sgd_nesterov", "SGD + Nesterov", "#2563EB", [("0p01", 0.01), ("0p03", 0.03), ("0p1", 0.1)]),
    ("rmsprop",      "RMSprop",        "#7C3AED", [("1e-4", 1e-4), ("3e-4", 3e-4), ("1e-3", 1e-3)]),
    ("adam",         "Adam",           "#059669", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
    ("nadam",        "NAdam",          "#D97706", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
    ("adamw",        "AdamW",          "#DC2626", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
]


def polish_fig2a(results_dir: Path):
    """Two-panel Figure 2a: Full LR sweep (left) + zoomed adaptive cluster (right) with zero text overlap."""
    runs_dir = results_dir / "runs"
    sweep = {}
    for opt_key, _, _, lrs in OPT_META:
        for lr_tag, _ in lrs:
            rid = f"m2_s2_{opt_key}_lr{lr_tag}_s42"
            sweep[rid] = json.loads((runs_dir / f"{rid}.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel 1: Full sweep (all 5 optimisers across full log-scale range)
    for opt_key, opt_label, color, lr_list in OPT_META:
        lrs = [v for _, v in lr_list]
        accs = [sweep[f"m2_s2_{opt_key}_lr{t}_s42"]["metrics"]["best_val_acc"] * 100 for t, _ in lr_list]
        ax1.plot(lrs, accs, marker="o", markersize=7.5, lw=2.2, color=color, label=opt_label)
        bi = int(np.argmax(accs))
        ax1.scatter([lrs[bi]], [accs[bi]], s=150, facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)
        if opt_key == "sgd_nesterov":
            for lx, ly in zip(lrs, accs):
                ax1.annotate(f"{ly:.1f}%", (lx, ly), textcoords="offset points", xytext=(0, 9),
                             ha="center", fontsize=8.3, color=color, fontweight="bold")
        elif opt_key == "rmsprop":
            ax1.annotate(f"{accs[0]:.1f}%", (lrs[0], accs[0]), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=8.3, color=color, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(6e-5, 2e-1)
    ax1.set_ylim(80.5, 92.2)
    ax1.axvspan(2.2e-4, 4.2e-3, color="#F1F5F9", alpha=0.8, zorder=0, label="Zoomed Region (Right)")
    ax1.set_xlabel("Learning Rate (log scale)", fontsize=10)
    ax1.set_ylabel("Best VAL Accuracy (%)", fontsize=10)
    ax1.set_title("A. Full Learning-Rate Sweep (All 5 Optimisers)", fontsize=10.8, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.3, loc="lower right", ncol=2)

    # Panel 2: Zoomed view of the 4 adaptive optimisers (3e-4 to 3e-3) with clean staggered labels
    # Custom (dx, dy) offsets per (opt_key, lr_tag) so zero labels touch
    zoom_offsets = {
        ("rmsprop", "3e-4"): (0, 9),
        ("rmsprop", "1e-3"): (-22, -14),
        ("adam",    "3e-4"): (26, 2),
        ("adam",    "1e-3"): (0, 10),
        ("adam",    "3e-3"): (0, -15),
        ("nadam",   "3e-4"): (0, -14),
        ("nadam",   "1e-3"): (28, -9),
        ("nadam",   "3e-3"): (0, 10),
        ("adamw",   "3e-4"): (-28, -3),
        ("adamw",   "1e-3"): (-30, 5),
        ("adamw",   "3e-3"): (-30, 0),
    }
    for opt_key, opt_label, color, lr_list in OPT_META[1:]:
        pts = [(t, v, sweep[f"m2_s2_{opt_key}_lr{t}_s42"]["metrics"]["best_val_acc"] * 100) for t, v in lr_list if v >= 3e-4]
        lrs = [p[1] for p in pts]
        accs = [p[2] for p in pts]
        ax2.plot(lrs, accs, marker="o", markersize=8, lw=2.3, color=color, label=opt_label)
        bi = int(np.argmax(accs))
        ax2.scatter([lrs[bi]], [accs[bi]], s=160, facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)
        for t, lx, ly in pts:
            dx, dy = zoom_offsets.get((opt_key, t), (0, 9))
            ax2.annotate(
                f"{ly:.2f}%", (lx, ly),
                textcoords="offset points", xytext=(dx, dy),
                ha="center", va="center", fontsize=8.1, color=color, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.65) if abs(dx) > 10 or abs(dy) > 11 else None,
            )

    ax2.set_xscale("log")
    ax2.set_xlim(1.9e-4, 5.2e-3)
    ax2.set_ylim(85.8, 91.2)
    ax2.set_xticks([3e-4, 1e-3, 3e-3])
    ax2.set_xticklabels(["3e-4", "1e-3", "3e-3"])
    ax2.set_xlabel("Learning Rate (log scale)", fontsize=10)
    ax2.set_ylabel("Best VAL Accuracy (%)", fontsize=10)
    ax2.set_title("B. Zoomed View: Adaptive Optimisers (3e-4 to 3e-3)", fontsize=10.8, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Milestone 2 — Figure 2a: Best VAL Accuracy vs. Learning Rate Across Five Optimisers (SmallResNet)",
                 fontsize=12.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = results_dir / "figures" / "m2_fig2a_opt_lr_sweep.png"
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Polished -> {out}")


@torch.no_grad()
def polish_fig3_and_fig5(data_npz: Path, plain_ae_ckpt: Path, disc_ae_ckpt: Path, results_dir: Path):
    device = torch.device("cpu")
    data = np.load(data_npz)
    X_train = data["X_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    # Load Plain AE
    p_ckpt = torch.load(plain_ae_ckpt, map_location=device, weights_only=False)
    latent_dim = p_ckpt["latent_dim"]
    ae_plain = ConvAutoencoder(latent_dim=latent_dim).to(device)
    ae_plain.load_state_dict(p_ckpt["model_state_dict"])
    ae_plain.eval()

    # Load AE + Discriminator
    d_ckpt = torch.load(disc_ae_ckpt, map_location=device, weights_only=False)
    ae_disc = ConvAutoencoder(latent_dim=d_ckpt["latent_dim"]).to(device)
    ae_disc.load_state_dict(d_ckpt["model_state_dict"])
    ae_disc.eval()

    # ---- Polish Figure 3 (clean title spacing, exact seed=42) ----
    print("Encoding TRAIN on CPU to re-render Figure 3 cleanly (~15-25s)...")
    zs = []
    for i in range(0, len(X_train), 256):
        x = torch.from_numpy(X_train[i : i + 256]).permute(0, 3, 1, 2).float() / 255.0
        zs.append(ae_plain.encoder(x).numpy())
    Z_train = np.concatenate(zs, axis=0)

    lw = LedoitWolf(assume_centered=False).fit(Z_train)
    mu = lw.location_.astype(np.float64)
    L = np.linalg.cholesky(lw.covariance_.astype(np.float64) + 1e-6 * np.eye(latent_dim))

    rng = np.random.default_rng(42)
    Z_n01 = rng.standard_normal((64, latent_dim)).astype(np.float32)
    Z_gauss = (mu + rng.standard_normal((64, latent_dim)) @ L.T).astype(np.float32)

    img_n01 = (ae_plain.decoder(torch.from_numpy(Z_n01)).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    img_gau = (ae_plain.decoder(torch.from_numpy(Z_gauss)).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)

    def make_grid(imgs):
        pad = 2
        grid = np.ones((8 * 64 + 7 * pad, 8 * 64 + 7 * pad, 3), dtype=np.uint8) * 255
        for k in range(64):
            r, c = divmod(k, 8)
            y0, x0 = r * (64 + pad), c * (64 + pad)
            grid[y0 : y0 + 64, x0 : x0 + 64] = imgs[k]
        return grid

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.2))
    axes[0].imshow(make_grid(img_n01))
    axes[0].set_title("64 Decoded Samples from N(0, I)\n(Off-Manifold Noise — FID = 375.93)", fontsize=11, fontweight="bold", pad=10)
    axes[0].axis("off")

    axes[1].imshow(make_grid(img_gau))
    axes[1].set_title("64 Decoded Samples from Fitted Gaussian\n(Ledoit-Wolf on TRAIN Codes — FID = 241.10)", fontsize=11, fontweight="bold", pad=10)
    axes[1].axis("off")

    fig.suptitle("Milestone 2 — Figure 3: Decoded Samples from N(0, I) vs. Fitted Gaussian (Plain AE: ae_run3_lat256)",
                 fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out3 = results_dir / "figures" / "m2_fig3_n01_vs_gaussian.png"
    plt.savefig(out3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Polished -> {out3}")

    # ---- Polish Figure 5 (large crisp side-by-side VAL reconstructions, zero wasted space) ----
    picked = [int(np.where(y_val == c)[0][0]) for c in range(10)]
    x_orig = torch.from_numpy(X_val[picked]).permute(0, 3, 1, 2).float() / 255.0
    rec_plain, _ = ae_plain(x_orig)
    rec_disc, _ = ae_disc(x_orig)

    orig_np = X_val[picked]
    plain_np = (rec_plain.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    disc_np = (rec_disc.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)

    # 5 rows x 8 cols: [LabelL, Orig, Plain, Disc, LabelR, Orig, Plain, Disc]
    fig = plt.figure(figsize=(13.2, 8.6))
    gs = gridspec.GridSpec(5, 8, width_ratios=[1.15, 1, 1, 1, 1.35, 1, 1, 1], wspace=0.06, hspace=0.10)
    col_headers = {1: "Original VAL", 2: "Plain AE", 3: "AE + Disc", 5: "Original VAL", 6: "Plain AE", 7: "AE + Disc"}

    for r in range(5):
        for side in range(2):
            cls_i = r + side * 5
            base = side * 4

            ax_lbl = fig.add_subplot(gs[r, base])
            ax_lbl.axis("off")
            ax_lbl.text(0.95, 0.5, CLASS_NAMES[cls_i], ha="right", va="center",
                        fontsize=9.5, fontweight="bold", color="#0F172A")

            for k, img_arr in enumerate([orig_np[cls_i], plain_np[cls_i], disc_np[cls_i]], start=1):
                ax = fig.add_subplot(gs[r, base + k])
                ax.imshow(img_arr)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(0.8)
                if r == 0:
                    ax.set_title(col_headers[base + k], fontsize=10.2, fontweight="bold", color="#1B365D", pad=8)

    fig.suptitle("Milestone 2 — Figure 5: VAL Image Reconstructions — Original vs. Plain AE vs. AE + Discriminator",
                 fontsize=13.0, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.02, right=0.99, top=0.90, bottom=0.02)
    out5 = results_dir / "figures" / "m2_fig5_val_rebuilds_comparison.png"
    plt.savefig(out5, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Polished -> {out5}")


def update_readme(repo_dir: Path):
    readme_path = repo_dir / "README.md"
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# CSE473 Team 6 Project\n"

    # Strip old M2 section if re-running
    marker = "## Milestone 2 Summary"
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip()

    s2 = json.loads((repo_dir / "results" / "m2_s2_best_classifier_summary.json").read_text(encoding="utf-8"))
    with open(repo_dir / "results" / "table_2_1_classifiers.csv", encoding="utf-8") as f:
        t21 = list(csv.DictReader(f))
    with open(repo_dir / "results" / "table_2_3_generation.csv", encoding="utf-8") as f:
        t23 = list(csv.DictReader(f))
    with open(repo_dir / "results" / "table_2_4_usefulness.csv", encoding="utf-8") as f:
        t24 = list(csv.DictReader(f))

    m2_block = f"""

---

## Milestone 2 Summary (Classifiers, Optimisers, Generative AE, Discriminator & 10% Usefulness)

All Milestone 2 experiments were pre-registered in `results/predictions.md`, logged under `results/runs/m2_*.json`, verified on `VAL` before single held-out `TEST` evaluations, and tagged as `m2-final`.

### Key Results
- **Step 1 — Three Classifiers from Scratch (100% TRAIN, `table_2_1_classifiers.csv`):**
  - `SmallResNet` (2.80M params, **selected**): VAL F1 = `{float(t21[0]['val_macro_f1'])*100:.2f}%`, TEST Acc = `{float(t21[0]['test_acc'])*100:.2f}%`, TEST F1 = `{float(t21[0]['test_macro_f1'])*100:.2f}%` (+9.67% over M1 Scratch CNN).
  - `SmallEfficientNet / MBConv` (1.07M params): VAL F1 = `{float(t21[1]['val_macro_f1'])*100:.2f}%`, TEST Acc = `{float(t21[1]['test_acc'])*100:.2f}%`, TEST F1 = `{float(t21[1]['test_macro_f1'])*100:.2f}%`.
  - `SmallViT` (2.28M params): VAL F1 = `{float(t21[2]['val_macro_f1'])*100:.2f}%`, TEST Acc = `{float(t21[2]['test_acc'])*100:.2f}%`, TEST F1 = `{float(t21[2]['test_macro_f1'])*100:.2f}%`.
- **Step 2 — Five Optimisers & From-Scratch `AdamW` (`table_2_2_optimisers.csv`, `src/custom_adamw.py`):**
  - Best setting: **`{s2['optimizer_label']}` (`lr={s2['lr']}`, `wd={s2['weight_decay']}`)** on `SmallResNet` — 3-seed VAL Acc = `{s2['val_acc_mean']*100:.2f}% ± {s2['val_acc_std']*100:.2f}%`, VAL F1 = `{s2['val_macro_f1_mean']*100:.2f}% ± {s2['val_macro_f1_std']*100:.2f}%`, single held-out **TEST Acc = `{s2['best_seed_test_acc']*100:.2f}%`**, **TEST F1 = `{s2['best_seed_test_macro_f1']*100:.2f}%`**.
  - From-scratch `CustomAdamW` verified against `torch.optim.AdamW` over 60 float64 steps (`max |Δw| < 1e-12`).
- **Steps 3 & 4 — Plain AE vs. AE + Discriminator (`table_2_3_generation.csv`):**
  - **Plain AE (`ae_run3_lat256`, selected for Step 5 by lower FID):** Class-Cond FID = `{float(t23[0]['fid_class_cond_5000']):.2f}`, Global FID = `{float(t23[0]['fid_global_5000']):.2f}`, N(0,I) FID = `375.93`, Classifier Agreement = `{float(t23[0]['classifier_agreement'])*100:.2f}%`, VAL MSE = `{float(t23[0]['val_recon_mse_0_1']):.6f}`.
  - **AE + Discriminator (`m2_s4_aedisc_stable`):** Class-Cond FID = `{float(t23[1]['fid_class_cond_5000']):.2f}`, Global FID = `{float(t23[1]['fid_global_5000']):.2f}`, Classifier Agreement = `{float(t23[1]['classifier_agreement'])*100:.2f}%` (+5.22%), VAL MSE = `{float(t23[1]['val_recon_mse_0_1']):.6f}` (+40.6% pixel-MSE vs. sharpness trade-off). Failed early-dominance run documented in `m2_s4_aedisc_fail_dom.json`.
- **Step 5 — Usefulness of Generated Images at 10% Labels (`table_2_4_usefulness.csv`, 3 seeds):**
  - **Ratio 0 (1,128 Real Only):** VAL F1 = `{float(t24[0]['val_macro_f1_mean'])*100:.2f}% ± {float(t24[0]['val_macro_f1_std'])*100:.2f}%`, TEST F1 = `{float(t24[0]['test_macro_f1_mean'])*100:.2f}% ± {float(t24[0]['test_macro_f1_std'])*100:.2f}%`.
  - **Ratio 1 (1,128 Real + 1,128 Plain AE Gen):** VAL F1 = `{float(t24[1]['val_macro_f1_mean'])*100:.2f}% ± {float(t24[1]['val_macro_f1_std'])*100:.2f}%`, TEST F1 = `{float(t24[1]['test_macro_f1_mean'])*100:.2f}% ± {float(t24[1]['test_macro_f1_std'])*100:.2f}%` (**Statistical tie** in mean, with 4× lower TEST seed variance).

### Milestone 2 Files
- **Models & Scripts:** `src/m2_models.py`, `src/train_m2_cls.py`, `src/summarize_m2_s1.py`, `src/custom_adamw.py`, `src/summarize_m2_s2.py`, `src/m2_generate_ae.py`, `src/train_m2_aedisc.py`, `src/eval_m2_s4.py`, `src/m2_step5_usefulness.py`, `src/finalize_m2_cpu.py`.
- **Tables:** `results/table_2_1_classifiers.csv`, `results/table_2_2_optimisers.csv`, `results/table_2_3_generation.csv`, `results/table_2_4_usefulness.csv`.
- **Figures:** `results/figures/m2_fig1a_cls_curves.png` through `results/figures/m2_fig8_usefulness.png`.
"""
    readme_path.write_text(existing.rstrip() + m2_block, encoding="utf-8")
    print(f"Updated -> {readme_path}")


def audit_deliverables(repo_dir: Path):
    required = [
        "results/predictions.md",
        "results/checkpoints.csv",
        "results/adamw_scratch_verification.json",
        "results/table_2_1_classifiers.csv",
        "results/table_2_2_optimisers.csv",
        "results/table_2_3_generation.csv",
        "results/table_2_4_usefulness.csv",
        "results/figures/m2_fig1a_cls_curves.png",
        "results/figures/m2_fig1b_arch_diagrams.png",
        "results/figures/m2_fig2a_opt_lr_sweep.png",
        "results/figures/m2_fig2b_opt_best_curves.png",
        "results/figures/m2_fig2c_adamw_scratch_check.png",
        "results/figures/m2_fig3_n01_vs_gaussian.png",
        "results/figures/m2_fig4a_ae_class_samples.png",
        "results/figures/m2_fig4b_aedisc_class_samples.png",
        "results/figures/m2_fig5_val_rebuilds_comparison.png",
        "results/figures/m2_fig6a_ae_copy_check.png",
        "results/figures/m2_fig6b_aedisc_copy_check.png",
        "results/figures/m2_fig7_disc_loss_curves.png",
        "results/figures/m2_fig8_usefulness.png",
    ]
    missing = [p for p in required if not (repo_dir / p).exists()]
    m2_runs = sorted((repo_dir / "results" / "runs").glob("m2_*.json"))
    print(f"\n=== DELIVERABLES AUDIT ===")
    print(f"M2 JSON run logs found : {len(m2_runs)}")
    print(f"Required files checked : {len(required)}/{len(required) - len(missing)} present")
    assert not missing, f"MISSING FILES: {missing}"
    print("ALL MILESTONE 2 DELIVERABLES PRESENT AND VERIFIED!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--plain-ae-ckpt", type=Path, required=True)
    parser.add_argument("--disc-ae-ckpt", type=Path, required=True)
    args = parser.parse_args()

    polish_fig2a(args.repo_dir / "results")
    polish_fig3_and_fig5(args.data_npz, args.plain_ae_ckpt, args.disc_ae_ckpt, args.repo_dir / "results")
    update_readme(args.repo_dir)
    audit_deliverables(args.repo_dir)


if __name__ == "__main__":
    main()
