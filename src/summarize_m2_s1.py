import argparse
import csv
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from m2_models import build_m2_classifier
from train_m2_cls import preprocess_m2_batch


M2_RUNS = [
    ("m2_s1_resnet_t1", "SmallResNet (M2 Scratch)"),
    ("m2_s1_efficient_t1", "SmallEfficientNet / MBConv (M2 Scratch)"),
    ("m2_s1_vit_t1", "SmallViT (M2 Scratch)"),
]


def eval_test_once(model, loader, device, use_amp=True):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x_u8, y in loader:
            x = preprocess_m2_batch(x_u8, device, augment=False)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(preds)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return acc, macro_f1


def draw_box(ax, x, y, w, h, text, fc, ec="#1B365D", tc="white", fontsize=8.5, bold=True):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=1.3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color=tc,
        fontsize=fontsize, fontweight="bold" if bold else "normal"
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#334E68"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.28", color=color, lw=1.4)
    )


def save_block_diagrams(out_path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 7.8))
    fig.patch.set_facecolor("white")

    # 1. SmallResNet
    ax = axes[0]
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    ax.set_title("1. Residual Network — SmallResNet (2,797,610 params | 4 Stages, Skip Connections)", fontsize=10.5, fontweight="bold", color="#1B365D", loc="left", pad=4)

    r_boxes = [
        (0.1, 0.55, 1.25, 0.95, "Input\n64×64×3", "#F1F5F9", "#1F2933"),
        (1.65, 0.55, 1.35, 0.95, "Stem\nConv 3×3, 32\n64×64×32", "#1B365D", "white"),
        (3.30, 0.55, 1.45, 0.95, "Stage 1\n2× BasicBlock\n64×64×32", "#2563EB", "white"),
        (5.05, 0.55, 1.45, 0.95, "Stage 2 (↓2)\n2× BasicBlock\n32×32×64", "#2563EB", "white"),
        (6.80, 0.55, 1.45, 0.95, "Stage 3 (↓2)\n2× BasicBlock\n16×16×128", "#2563EB", "white"),
        (8.55, 0.55, 1.45, 0.95, "Stage 4 (↓2)\n2× BasicBlock\n8×8×256", "#2563EB", "white"),
        (10.30, 0.55, 2.15, 0.95, "Global AvgPool\nLinear(256 → 10)\n10 Class Logits", "#0F172A", "white"),
    ]
    for i, (x, y, w, h, txt, fc, tc) in enumerate(r_boxes):
        draw_box(ax, x, y, w, h, txt, fc=fc, tc=tc, fontsize=8.0)
        if i > 0:
            prev = r_boxes[i - 1]
            draw_arrow(ax, prev[0] + prev[2] + 0.03, 1.02, x - 0.03, 1.02)
    # Draw skip arcs over Stages 1-4
    for x0 in [3.30, 5.05, 6.80, 8.55]:
        arc = patches.FancyArrowPatch(
            (x0 + 0.15, 1.54), (x0 + 1.30, 1.54),
            connectionstyle="arc3,rad=-0.35", arrowstyle="->,head_width=0.18", color="#D97706", lw=1.6
        )
        ax.add_patch(arc)
        ax.text(x0 + 0.72, 1.88, "+ skip (x)", ha="center", va="center", fontsize=7.5, color="#B45309", fontweight="bold")

    # 2. SmallEfficientNet (MBConv)
    ax = axes[1]
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    ax.set_title("2. Efficient Network — SmallEfficientNet / MBConv (1,072,394 params | Depthwise Separable Inverted Residuals)", fontsize=10.5, fontweight="bold", color="#065F46", loc="left", pad=4)

    e_boxes = [
        (0.1, 0.55, 1.15, 0.95, "Input\n64×64×3", "#F1F5F9", "#1F2933"),
        (1.50, 0.55, 1.25, 0.95, "Stem\nConv 3×3, 24\n64×64×24", "#065F46", "white"),
        (3.00, 0.55, 1.40, 0.95, "MBConv ×3\nt=1→6 (↓2)\n32×32×24", "#0D9488", "white"),
        (4.65, 0.55, 1.40, 0.95, "MBConv ×2\nt=6 (↓2)\n16×16×40", "#0D9488", "white"),
        (6.30, 0.55, 1.50, 0.95, "MBConv ×5\nt=6 (↓2)\n8×8×112", "#0D9488", "white"),
        (8.05, 0.55, 1.40, 0.95, "MBConv ×2\nt=6 (↓2)\n4×4×160", "#0D9488", "white"),
        (9.70, 0.55, 2.75, 0.95, "1×1 Conv (320) + AvgPool\nDropout(0.2) + Linear(320→10)\n10 Class Logits", "#0F172A", "white"),
    ]
    for i, (x, y, w, h, txt, fc, tc) in enumerate(e_boxes):
        draw_box(ax, x, y, w, h, txt, fc=fc, ec="#065F46", tc=tc, fontsize=7.9)
        if i > 0:
            prev = e_boxes[i - 1]
            draw_arrow(ax, prev[0] + prev[2] + 0.03, 1.02, x - 0.03, 1.02, color="#065F46")
    ax.text(6.3, 0.18, "Inside each MBConv block:  1×1 Expand (BN+ReLU6)  →  3×3 Depthwise Conv (BN+ReLU6)  →  1×1 Project (BN, linear)  +  Skip (when stride=1)",
            ha="center", va="center", fontsize=8.3, style="italic", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#A7F3D0"))

    # 3. SmallViT
    ax = axes[2]
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    ax.set_title("3. Vision Transformer — SmallViT (2,277,706 params | 8×8 Patches, 6 Encoder Layers, 6 Attention Heads)", fontsize=10.5, fontweight="bold", color="#9A3412", loc="left", pad=4)

    v_boxes = [
        (0.1, 0.55, 1.25, 0.95, "Input\n64×64×3", "#F1F5F9", "#1F2933"),
        (1.65, 0.55, 1.65, 0.95, "Patch Embed\n8×8 Non-overlap\n64 Tokens × 192", "#C2410C", "white"),
        (3.60, 0.55, 1.75, 0.95, "Prepend [CLS]\n+ Learned PosEmb\n65 Tokens × 192", "#EA580C", "white"),
        (5.65, 0.55, 2.65, 0.95, "6× Transformer Encoder\nLN → MHSA(6h) + Skip\nLN → MLP(192→576→192) + Skip", "#D97706", "white"),
        (8.60, 0.55, 1.55, 0.95, "Extract [CLS]\nToken Output\n(192-D)", "#9A3412", "white"),
        (10.45, 0.55, 2.00, 0.95, "LayerNorm\nLinear(192 → 10)\n10 Class Logits", "#0F172A", "white"),
    ]
    for i, (x, y, w, h, txt, fc, tc) in enumerate(v_boxes):
        draw_box(ax, x, y, w, h, txt, fc=fc, ec="#9A3412", tc=tc, fontsize=7.9)
        if i > 0:
            prev = v_boxes[i - 1]
            draw_arrow(ax, prev[0] + prev[2] + 0.03, 1.02, x - 0.03, 1.02, color="#9A3412")

    plt.suptitle("Milestone 2 — Step 1: Block Diagrams of the Three Scratch Classifiers (Adapted for 64×64 RGB)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    data = np.load(args.data_npz)
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).contiguous()
    y_test = torch.from_numpy(data["y_test"]).long()
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False, num_workers=2)

    # Load M1 references from table_1_3_classification.csv
    m1_rows = {}
    with open(args.results_dir / "table_1_3_classification.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m1_rows[r["run_id"]] = r

    table_rows = []
    m2_records = {}

    # 1. Evaluate the 3 M2 classifiers ONCE on TEST
    for run_id, label in M2_RUNS:
        rec = json.loads((args.results_dir / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
        m2_records[run_id] = (label, rec)

        ckpt = torch.load(args.ckpt_dir / run_id / "best.pt", map_location=device, weights_only=False)
        model = build_m2_classifier(ckpt["arch"], num_classes=10, dropout=ckpt.get("dropout")).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        test_acc, test_f1 = eval_test_once(model, test_loader, device, use_amp=use_amp)

        # Store test metrics inside summary (do not alter original VAL training record structure)
        table_rows.append({
            "run_id": run_id,
            "model_label": label,
            "params": rec["trainable_parameters"],
            "val_acc": rec["metrics"]["best_val_acc"],
            "val_macro_f1": rec["metrics"]["best_val_macro_f1"],
            "test_acc": round(test_acc, 5),
            "test_macro_f1": round(test_f1, 5),
            "training_time_sec": rec["training_time_sec"],
            "peak_gpu_memory_mb": rec["peak_gpu_memory_mb"],
            "selected": "",
        })

    # Mark winner among the 3 M2 models by VAL macro-F1
    best_m2 = max(table_rows, key=lambda r: float(r["val_macro_f1"]))
    best_m2["selected"] = "YES (Steps 2 & 5)"

    # 2. Append M1 comparisons (Fine-tuned AE, Scratch CNN, and Pretrained ResNet-18 TEST-only)
    for m1_id, label, val_only_na in [
        ("cls_100pct_finetune_ae", "M1 Fine-tuned AE Encoder", False),
        ("cls_100pct_scratch_cnn", "M1 Supervised CNN (Scratch)", False),
        ("cls_100pct_pretrained_resnet18", "M1 Pretrained ResNet-18 (Ref., TEST only)", True),
    ]:
        mr = m1_rows[m1_id]
        table_rows.append({
            "run_id": m1_id,
            "model_label": label,
            "params": int(mr["trainable_params"]),
            "val_acc": "N/A (TEST only)" if val_only_na else float(mr["val_acc"]),
            "val_macro_f1": "N/A (TEST only)" if val_only_na else float(mr["val_macro_f1"]),
            "test_acc": float(mr["test_acc"]),
            "test_macro_f1": float(mr["test_macro_f1"]),
            "training_time_sec": float(mr["training_time_sec"]),
            "peak_gpu_memory_mb": float(mr["peak_gpu_memory_mb"]),
            "selected": "",
        })

    out_csv = args.results_dir / "table_2_1_classifiers.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    # 3. Generate Figure 1a: Training & VAL curves of the 3 classifiers
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    colors = {
        "m2_s1_resnet_t1": "#2563EB",
        "m2_s1_efficient_t1": "#0D9488",
        "m2_s1_vit_t1": "#EA580C",
    }
    short_lbl = {
        "m2_s1_resnet_t1": "SmallResNet (2.80M)",
        "m2_s1_efficient_t1": "SmallEfficientNet (1.07M)",
        "m2_s1_vit_t1": "SmallViT (2.28M)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
    for rid, _ in M2_RUNS:
        _, rec = m2_records[rid]
        hist = rec["history"]
        c = colors[rid]
        lbl = f"{short_lbl[rid]} | best VAL F1={rec['metrics']['best_val_macro_f1']*100:.2f}%"
        axes[0].plot(hist["step"], [v * 100 for v in hist["train_acc"]], color=c, lw=2.0, label=short_lbl[rid])
        axes[1].plot(hist["step"], [v * 100 for v in hist["val_macro_f1"]], color=c, lw=2.2, label=lbl)

    # Add horizontal reference line for M1 Scratch CNN on VAL
    m1_base_f1 = float(m1_rows["cls_100pct_scratch_cnn"]["val_macro_f1"]) * 100
    axes[1].axhline(m1_base_f1, color="#64748B", linestyle="--", lw=1.4, label=f"M1 Scratch CNN VAL F1 ({m1_base_f1:.2f}%)")

    axes[0].set_title("TRAIN Accuracy vs. Training Steps", fontsize=11, fontweight="bold")
    axes[1].set_title("VAL Macro-F1 vs. Training Steps", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Training Step")
        ax.set_ylim(25, 103)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
    axes[0].set_ylabel("Score (%)")

    plt.suptitle("Milestone 2 — Figure 1a: Training & Validation Curves of Three Scratch Classifiers (100% Labels)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "m2_fig1a_cls_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Generate Figure 1b: Block Diagrams
    save_block_diagrams(fig_dir / "m2_fig1b_arch_diagrams.png")

    print("\n=== TABLE 2.1: MILESTONE 2 STEP 1 CLASSIFIERS (VAL & SINGLE HELD-OUT TEST) ===")
    print(f"{'Model':42s} | {'Params':10s} | {'VAL F1':8s} | {'TEST Acc':8s} | {'TEST F1':8s} | {'Selected'}")
    print("-" * 108)
    for r in table_rows:
        vf_str = f"{r['val_macro_f1']*100:6.2f}%" if isinstance(r["val_macro_f1"], float) else "  N/A  "
        print(f"{r['model_label']:42s} | {r['params']:10,d} | {vf_str:8s} | {r['test_acc']*100:7.2f}% | {r['test_macro_f1']*100:7.2f}% | {r['selected']}")
    print("\nSaved table_2_1_classifiers.csv, m2_fig1a_cls_curves.png, and m2_fig1b_arch_diagrams.png!")


if __name__ == "__main__":
    main()
