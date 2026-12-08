import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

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


def encode_all(model, X_u8: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(X_u8), batch_size):
            batch = torch.from_numpy(X_u8[i : i + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
            z = model.encoder(batch)
            zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def decode_batch(model, Z: np.ndarray, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        zt = torch.from_numpy(Z.astype(np.float32)).to(device)
        imgs = model.decoder(zt).cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)
    return imgs


def main():
    parser = argparse.ArgumentParser(description="Step 3: Latent space analysis (t-SNE, traversals, interpolations).")
    parser.add_argument("--data-npz", type=Path, default=Path("/content/team6_imagenet64.npz"))
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/ae/ae_run3_lat256/best.pt"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load chosen AE and encode all VAL images
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    latent_dim = ckpt["latent_dim"]
    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = np.load(args.data_npz)
    X_val, y_val = data["X_val"], data["y_val"]
    Z_val = encode_all(model, X_val, device)
    print(f"Encoded {len(Z_val)} VAL images -> latent matrix shape: {Z_val.shape}")

    # 2. Figure 4a: 2D t-SNE Map
    tsne = TSNE(n_components=2, perplexity=30, random_state=args.seed, init="pca", learning_rate="auto")
    Z_2d = tsne.fit_transform(Z_val)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls_idx in range(10):
        mask = y_val == cls_idx
        ax.scatter(
            Z_2d[mask, 0],
            Z_2d[mask, 1],
            s=18,
            alpha=0.75,
            color=cmap(cls_idx),
            label=CLASS_NAMES[cls_idx],
        )
        cx, cy = Z_2d[mask, 0].mean(), Z_2d[mask, 1].mean()
        ax.text(
            cx,
            cy,
            str(cls_idx),
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=cmap(cls_idx), lw=1.5, alpha=0.85),
        )

    ax.set_title(f"Figure 4a: 2D t-SNE Map of VAL Latent Vectors (dim={latent_dim}, N={len(Z_val)})", fontsize=12)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=True)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4a_latent_tsne.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Objective Overlap Analysis (5-NN in full latent space) + Figure 4d: Overlap Examples
    nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(Z_val)
    dists, indices = nn.kneighbors(Z_val)

    pair_counts = Counter()
    pair_examples = {}
    same_class_hits = 0
    total_neighbors = 0

    for i in range(len(Z_val)):
        ci = int(y_val[i])
        for rank in range(1, 6):
            j = int(indices[i, rank])
            cj = int(y_val[j])
            total_neighbors += 1
            if ci == cj:
                same_class_hits += 1
            else:
                pair = (min(ci, cj), max(ci, cj))
                pair_counts[pair] += 1
                dist_ij = float(dists[i, rank])
                if pair not in pair_examples:
                    pair_examples[pair] = []
                pair_examples[pair].append((dist_ij, i, j))

    top_pairs = pair_counts.most_common(5)
    same_class_rate = same_class_hits / total_neighbors

    overlap_report = {
        "latent_dim": int(latent_dim),
        "val_samples": int(len(Z_val)),
        "latent_5nn_same_class_rate": round(same_class_rate, 4),
        "top_overlapping_pairs": [
            {
                "class_a": CLASS_NAMES[p[0]],
                "class_b": CLASS_NAMES[p[1]],
                "cross_class_5nn_edges": count,
            }
            for p, count in top_pairs
        ],
    }

    # Plot 5 closest cross-class VAL pairs from the #1 most overlapping pair
    top_pair = top_pairs[0][0]
    candidates = sorted(pair_examples[top_pair], key=lambda x: x[0])
    chosen_pairs = []
    used_imgs = set()
    for d, i, j in candidates:
        if i not in used_imgs and j not in used_imgs:
            chosen_pairs.append((d, i, j))
            used_imgs.add(i)
            used_imgs.add(j)
        if len(chosen_pairs) == 5:
            break

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    for col, (d, i, j) in enumerate(chosen_pairs):
        # Put class top_pair[0] on top row, top_pair[1] on bottom row
        idx_a, idx_b = (i, j) if y_val[i] == top_pair[0] else (j, i)
        axes[0, col].imshow(X_val[idx_a])
        axes[1, col].imshow(X_val[idx_b])
        axes[0, col].set_title(f"dist={d:.2f}", fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    axes[0, 0].text(-6, 32, CLASS_NAMES[top_pair[0]], va="center", ha="right", fontsize=9, fontweight="bold")
    axes[1, 0].text(-6, 32, CLASS_NAMES[top_pair[1]], va="center", ha="right", fontsize=9, fontweight="bold")
    plt.suptitle("Figure 4d: Closest Overlapping VAL Examples in Latent Space", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4d_overlap_examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Figure 4b: Latent Traversals (top 6 highest-variance dimensions, -3 std to +3 std)
    dim_vars = Z_val.var(axis=0)
    dim_means = Z_val.mean(axis=0)
    dim_stds = Z_val.std(axis=0)
    top_dims = np.argsort(dim_vars)[::-1][:6]

    # Pick a clear base image (first beach wagon image near its class centroid)
    base_cls = 5
    cls_idxs = np.where(y_val == base_cls)[0]
    cls_center = Z_val[cls_idxs].mean(axis=0)
    base_idx = cls_idxs[np.argmin(np.linalg.norm(Z_val[cls_idxs] - cls_center, axis=1))]
    z_base = Z_val[base_idx].copy()

    sigmas = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    fig, axes = plt.subplots(len(top_dims), len(sigmas), figsize=(11, 9.5))

    for row, d_idx in enumerate(top_dims):
        z_steps = []
        for s in sigmas:
            z_mod = z_base.copy()
            z_mod[d_idx] = dim_means[d_idx] + s * dim_stds[d_idx]
            z_steps.append(z_mod)
        decoded = decode_batch(model, np.stack(z_steps, axis=0), device)

        for col, s in enumerate(sigmas):
            ax = axes[row, col]
            ax.imshow(decoded[col])
            ax.axis("off")
            if row == 0:
                ax.set_title(f"{s:+.0f}σ", fontsize=10, fontweight="bold")
        axes[row, 0].text(
            -6,
            32,
            f"Dim {d_idx}\n(var={dim_vars[d_idx]:.2f})",
            va="center",
            ha="right",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.suptitle(
        f"Figure 4b: Latent Traversals of Top 6 Most-Varying Dimensions (Base: {CLASS_NAMES[base_cls]})",
        fontsize=12,
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4b_latent_traversals.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. Figure 4c: Latent Interpolations across 4 different class pairs (7 steps: 0% to 100%)
    interp_class_pairs = [
        (3, 4),  # Yorkshire terrier -> wire-haired fox terrier
        (2, 7),  # grey whale -> snowmobile
        (5, 8),  # beach wagon -> vending machine
        (0, 9),  # black grouse -> trifle
    ]
    ts = np.linspace(0.0, 1.0, 7)

    fig, axes = plt.subplots(len(interp_class_pairs), len(ts), figsize=(11.5, 6.8))
    for row, (ca, cb) in enumerate(interp_class_pairs):
        # Pick representative VAL image closest to each class's latent mean
        idxs_a = np.where(y_val == ca)[0]
        idx_a = idxs_a[np.argmin(np.linalg.norm(Z_val[idxs_a] - Z_val[idxs_a].mean(axis=0), axis=1))]
        idxs_b = np.where(y_val == cb)[0]
        idx_b = idxs_b[np.argmin(np.linalg.norm(Z_val[idxs_b] - Z_val[idxs_b].mean(axis=0), axis=1))]

        z_a, z_b = Z_val[idx_a], Z_val[idx_b]
        z_mix = np.stack([(1.0 - t) * z_a + t * z_b for t in ts], axis=0)
        decoded = decode_batch(model, z_mix, device)

        for col, t in enumerate(ts):
            ax = axes[row, col]
            ax.imshow(decoded[col])
            ax.axis("off")
            if row == 0:
                ax.set_title(f"t = {int(round(t * 100))}%", fontsize=10, fontweight="bold")

        axes[row, 0].text(
            -6,
            32,
            f"{CLASS_NAMES[ca].split(': ')[1]}\n↓\n{CLASS_NAMES[cb].split(': ')[1]}",
            va="center",
            ha="right",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.suptitle("Figure 4c: Latent Space Linear Interpolations Between Different Classes", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4c_latent_interpolations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    overlap_report["top_6_varying_dims"] = [
        {"dim": int(d), "variance": round(float(dim_vars[d]), 4), "std": round(float(dim_stds[d]), 4)}
        for d in top_dims
    ]
    summary_path = args.results_dir / "latent_analysis_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(overlap_report, f, indent=2)

    print("\n=== STEP 3 DONE! Latent Analysis Summary ===")
    print(json.dumps(overlap_report, indent=2))


if __name__ == "__main__":
    main()
