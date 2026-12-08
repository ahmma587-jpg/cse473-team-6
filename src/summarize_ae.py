import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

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

RUN_IDS = [
    "ae_run1_default_lat128",
    "ae_run2_lat64",
    "ae_run3_lat256",
    "ae_run4_denoise_lat128",
]


def main():
    parser = argparse.ArgumentParser(description="Build Table 1.2, Fig 2, and Fig 3.")
    parser.add_argument("--data-npz", type=Path, default=Path("/content/team6_imagenet64.npz"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/ae"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--chosen-run", type=str, default=None, help="Override chosen AE run_id")
    args = parser.parse_args()

    runs = []
    for rid in RUN_IDS:
        p = args.results_dir / "runs" / f"{rid}.json"
        with open(p, "r", encoding="utf-8") as f:
            runs.append(json.load(f))

    best_run_id = args.chosen_run or min(runs, key=lambda r: r["metrics"]["best_val_mse"])["run_id"]

    # 1. Table 1.2 CSV
    table_rows = []
    for r in runs:
        cfg = r["config"]
        table_rows.append(
            {
                "run_id": r["run_id"],
                "latent_dim": cfg["latent_dim"],
                "denoising": cfg["denoising"],
                "noise_std": cfg["noise_std"],
                "epochs": cfg["epochs"],
                "parameters": r["num_parameters"],
                "best_val_mse": r["metrics"]["best_val_mse"],
                "final_val_mse": r["metrics"]["final_val_mse"],
                "training_time_sec": r["training_time_sec"],
                "peak_gpu_memory_mb": r["peak_gpu_memory_mb"],
                "chosen": "YES" if r["run_id"] == best_run_id else "",
            }
        )

    table_path = args.results_dir / "table_1_2_autoencoder.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"Saved {table_path} (Chosen AE: {best_run_id})")

    # 2. Figure 2: Training & VAL reconstruction error curves
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for r in runs:
        label = f"{r['run_id'].replace('ae_', '')} (best={r['metrics']['best_val_mse']:.4f})"
        ep = r["history"]["epoch"]
        axes[0].plot(ep, r["history"]["train_mse"], label=label, linewidth=2)
        axes[1].plot(ep, r["history"]["val_mse"], label=label, linewidth=2)

    axes[0].set_title("TRAIN Reconstruction Error (MSE)")
    axes[1].set_title("VAL Reconstruction Error (Clean MSE)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Per-pixel MSE ([0, 1] scale)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle("Figure 2: Convolutional Autoencoder Training Curves (4 Runs)", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_ae_training_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Figure 3: Reconstructions of VAL images for every class (using chosen AE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.ckpt_dir / best_run_id / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ConvAutoencoder(latent_dim=ckpt["latent_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = np.load(args.data_npz)
    X_val, y_val = data["X_val"], data["y_val"]

    fig, axes = plt.subplots(10, 4, figsize=(7.5, 16))
    rng = np.random.default_rng(42)

    with torch.no_grad():
        for cls_idx in range(10):
            idxs = np.where(y_val == cls_idx)[0]
            chosen_idxs = rng.choice(idxs, size=2, replace=False)
            imgs = X_val[chosen_idxs]
            inp = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 255.0
            recons, _ = model(inp)
            recons = recons.cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)

            for pair_i in range(2):
                ax_orig = axes[cls_idx, pair_i * 2]
                ax_rec = axes[cls_idx, pair_i * 2 + 1]
                ax_orig.imshow(imgs[pair_i])
                ax_rec.imshow(recons[pair_i])
                ax_orig.axis("off")
                ax_rec.axis("off")
                if cls_idx == 0:
                    ax_orig.set_title(f"Original #{pair_i+1}", fontsize=9)
                    ax_rec.set_title(f"Rebuilt #{pair_i+1}", fontsize=9)
            axes[cls_idx, 0].text(
                -5, 32, CLASS_NAMES[cls_idx], va="center", ha="right", fontsize=9, fontweight="bold"
            )

    plt.suptitle(f"Figure 3: VAL Reconstructions per Class ({best_run_id})", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_ae_reconstructions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig 2 and Fig 3 successfully!")


if __name__ == "__main__":
    main()
