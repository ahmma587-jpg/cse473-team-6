import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from train_cls import build_classifier, preprocess_batch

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

SHORT_NAMES = [
    "grouse", "wallaby", "whale", "yorkie", "fox terr.",
    "wagon", "fur coat", "snowmob.", "vending", "trifle",
]

MODELS = [
    ("linear_probe", "Linear Probe"),
    ("mlp_probe", "MLP Probe"),
    ("finetune_ae", "Fine-tuned AE"),
    ("scratch_cnn", "Scratch CNN"),
    ("pretrained_resnet18", "Pretrained ResNet-18"),
]

REGIMES = ["100pct", "10pct"]


def predict_split(model, loader, model_type: str, device, use_amp: bool = False):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x_u8, y in loader:
            x = preprocess_batch(x_u8, model_type, device, augment=False)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser(description="Single final TEST evaluation + Table 1.3 + Figures 5-7.")
    parser.add_argument("--data-npz", type=Path, default=Path("/content/team6_imagenet64.npz"))
    parser.add_argument(
        "--ae-ckpt",
        type=Path,
        default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/ae/ae_run3_lat256/best.pt"),
    )
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/content/drive/MyDrive/CSE473_Team6/checkpoints/cls"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load TEST split ONCE
    data = np.load(args.data_npz)
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).contiguous()
    y_test = torch.from_numpy(data["y_test"]).long()
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False, num_workers=2)

    table_rows = []
    detailed_summary = {}
    cms_100 = {}
    histories = {"100pct": {}, "10pct": {}}

    for regime in REGIMES:
        for model_key, model_label in MODELS:
            run_id = f"cls_{regime}_{model_key}"
            run_json = args.results_dir / "runs" / f"{run_id}.json"
            with open(run_json, "r", encoding="utf-8") as f:
                rec = json.load(f)
            histories[regime][model_key] = (model_label, rec["history"])

            ckpt_path = args.ckpt_dir / run_id / "best.pt"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = build_classifier(model_key, ae_ckpt_path=args.ae_ckpt, num_classes=10, device=device).to(device)
            model.load_state_dict(ckpt["model_state_dict"])

            use_amp = torch.cuda.is_available() and (model_key == "pretrained_resnet18")
            y_true, y_pred = predict_split(model, test_loader, model_key, device, use_amp=use_amp)

            test_acc = float((y_pred == y_true).mean())
            test_f1 = float(f1_score(y_true, y_pred, average="macro"))
            per_cls_f1 = f1_score(y_true, y_pred, average=None)
            cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
            per_cls_acc = cm.diagonal() / cm.sum(axis=1)

            if regime == "100pct":
                cms_100[model_key] = (model_label, cm, test_acc)

            # Find top 3 most confused pairs (off-diagonal)
            off_diag = []
            for i in range(10):
                for j in range(10):
                    if i != j and cm[i, j] > 0:
                        off_diag.append((int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]))
            off_diag.sort(reverse=True)

            table_rows.append(
                {
                    "run_id": run_id,
                    "regime": regime,
                    "model_type": model_key,
                    "model_label": model_label,
                    "trainable_params": rec["trainable_parameters"],
                    "total_params": rec["total_parameters"],
                    "val_acc": rec["metrics"]["best_val_acc"],
                    "val_macro_f1": rec["metrics"]["best_val_macro_f1"],
                    "test_acc": round(test_acc, 5),
                    "test_macro_f1": round(test_f1, 5),
                    "training_time_sec": rec["training_time_sec"],
                    "peak_gpu_memory_mb": rec["peak_gpu_memory_mb"],
                }
            )

            detailed_summary[run_id] = {
                "test_acc": round(test_acc, 5),
                "test_macro_f1": round(test_f1, 5),
                "per_class_acc": {CLASS_NAMES[i]: round(float(per_cls_acc[i]), 4) for i in range(10)},
                "per_class_f1": {CLASS_NAMES[i]: round(float(per_cls_f1[i]), 4) for i in range(10)},
                "top_confusions": [
                    {"true": t, "predicted": p, "count": c} for c, t, p in off_diag[:5]
                ],
            }

    # 1. Save Table 1.3 CSV & detailed JSON
    table_path = args.results_dir / "table_1_3_classification.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    summary_path = args.results_dir / "test_evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(detailed_summary, f, indent=2)

    # 2. Figure 5: TEST Accuracy & Macro-F1 Comparison (100% vs 10%)
    labels = [m[1] for m in MODELS]
    acc_100 = [r["test_acc"] * 100 for r in table_rows if r["regime"] == "100pct"]
    acc_10 = [r["test_acc"] * 100 for r in table_rows if r["regime"] == "10pct"]
    f1_100 = [r["test_macro_f1"] * 100 for r in table_rows if r["regime"] == "100pct"]
    f1_10 = [r["test_macro_f1"] * 100 for r in table_rows if r["regime"] == "10pct"]

    x = np.arange(len(labels))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    for ax, v100, v10, title in [
        (axes[0], acc_100, acc_10, "TEST Accuracy (%)"),
        (axes[1], f1_100, f1_10, "TEST Macro-F1 (%)"),
    ]:
        b1 = ax.bar(x - w / 2, v100, w, label="100% Labels (11,274)", color="#2563eb")
        b2 = ax.bar(x + w / 2, v10, w, label="10% Labels (1,128)", color="#f59e0b")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    axes[0].set_ylabel("Score (%)")
    plt.suptitle("Figure 5: Classification Performance on Held-Out TEST Set (N=500)", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_cls_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Figure 6: 2x2 Confusion Matrices on TEST (100% Regime)
    plot_keys = ["linear_probe", "finetune_ae", "scratch_cnn", "pretrained_resnet18"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    for ax, k in zip(axes.flat, plot_keys):
        title_lbl, cm, acc = cms_100[k]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=50)
        ax.set_title(f"{title_lbl} — TEST Acc: {acc*100:.1f}%", fontsize=11, fontweight="bold")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(SHORT_NAMES, rotation=40, ha="right", fontsize=8)
        ax.set_yticklabels(SHORT_NAMES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(10):
            for j in range(10):
                val = cm[i, j]
                if val > 0:
                    ax.text(j, i, str(val), ha="center", va="center", fontsize=8,
                            color="white" if val > 25 else "black")

    plt.suptitle("Figure 6: TEST Confusion Matrices (100% Labels, 50 Images per Class)", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Figure 7: VAL Accuracy Learning Curves (100% vs 10%)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    for ax, regime, title in [
        (axes[0], "100pct", "100% Labels — VAL Accuracy Curves"),
        (axes[1], "10pct", "10% Labels — VAL Accuracy Curves"),
    ]:
        for model_key, _ in MODELS:
            lbl, hist = histories[regime][model_key]
            ax.plot(hist["epoch"], [v * 100 for v in hist["val_acc"]], label=lbl, linewidth=2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
    axes[0].set_ylabel("VAL Accuracy (%)")
    plt.suptitle("Figure 7: Classifier Validation Accuracy Curves Across Label Regimes", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_cls_learning_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("=== FINAL TEST EVALUATION COMPLETE (Table 1.3) ===")
    print(f"{'Run ID':34s} | {'VAL Acc':7s} | {'TEST Acc':8s} | {'TEST F1':7s}")
    print("-" * 66)
    for r in table_rows:
        print(f"{r['run_id']:34s} | {r['val_acc']:.4f}  | {r['test_acc']:.4f}   | {r['test_macro_f1']:.4f}")
    print("\nSaved Table 1.3, test_evaluation_summary.json, and Figures 5, 6, 7!")


if __name__ == "__main__":
    main()
