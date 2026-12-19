import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from m2_models import build_m2_classifier
from train_m2_cls import preprocess_m2_batch

OPT_META = [
    ("sgd_nesterov", "SGD + Nesterov", "#2563EB", [("0p01", 0.01), ("0p03", 0.03), ("0p1", 0.1)]),
    ("rmsprop",      "RMSprop",        "#7C3AED", [("1e-4", 1e-4), ("3e-4", 3e-4), ("1e-3", 1e-3)]),
    ("adam",         "Adam",           "#059669", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
    ("nadam",        "NAdam",          "#D97706", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
    ("adamw",        "AdamW",          "#DC2626", [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)]),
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
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    return acc, macro_f1, cm


def main():
    parser = argparse.ArgumentParser(description="Summarize M2 Step 2 (Table 2.2, Fig 2a/2b, single TEST eval).")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs_dir = args.results_dir / "runs"
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all 15 sweep runs (seed 42)
    sweep_records = {}
    best_per_opt = {}
    overall_best_rec = None
    overall_best_meta = None

    table_rows = []

    for opt_key, opt_label, color, lr_list in OPT_META:
        opt_runs = []
        for lr_tag, lr_val in lr_list:
            rid = f"m2_s2_{opt_key}_lr{lr_tag}_s42"
            rec = json.loads((runs_dir / f"{rid}.json").read_text(encoding="utf-8"))
            sweep_records[rid] = rec
            opt_runs.append((lr_tag, lr_val, rec))

        best_lr_tag, best_lr_val, best_opt_rec = max(
            opt_runs, key=lambda x: x[2]["metrics"]["best_val_macro_f1"]
        )
        best_per_opt[opt_key] = (opt_label, color, best_lr_tag, best_lr_val, best_opt_rec)

        if overall_best_rec is None or best_opt_rec["metrics"]["best_val_macro_f1"] > overall_best_rec["metrics"]["best_val_macro_f1"]:
            overall_best_rec = best_opt_rec
            overall_best_meta = (opt_key, opt_label, best_lr_tag, best_lr_val)

        for lr_tag, lr_val, rec in opt_runs:
            m = rec["metrics"]
            is_opt_best = (rec["run_id"] == best_opt_rec["run_id"])
            table_rows.append({
                "run_id": rec["run_id"],
                "optimizer": opt_label,
                "lr": lr_val,
                "weight_decay": rec["config"]["weight_decay"],
                "seed": rec["config"]["seed"],
                "best_val_acc": m["best_val_acc"],
                "best_val_macro_f1": m["best_val_macro_f1"],
                "steps_to_90pct": m["steps_to_90pct_best_val_acc"],
                "global_step": rec["global_step"],
                "training_time_sec": rec["training_time_sec"],
                "peak_gpu_mb": rec["peak_gpu_memory_mb"],
                "test_acc": "",
                "test_macro_f1": "",
                "notes": "Best LR for optimiser" if is_opt_best else "",
            })

    # 2. Load all 3 seeds (42, 123, 456) for the overall winning setting
    win_opt_key, win_opt_label, win_lr_tag, win_lr_val = overall_best_meta
    win_base_id = f"m2_s2_{win_opt_key}_lr{win_lr_tag}"
    seed_recs = []
    for s in (42, 123, 456):
        rid = f"{win_base_id}_s{s}"
        rec = json.loads((runs_dir / f"{rid}.json").read_text(encoding="utf-8"))
        seed_recs.append(rec)

    val_accs = [r["metrics"]["best_val_acc"] for r in seed_recs]
    val_f1s = [r["metrics"]["best_val_macro_f1"] for r in seed_recs]
    steps_90 = [r["metrics"]["steps_to_90pct_best_val_acc"] for r in seed_recs]
    times_sec = [r["training_time_sec"] for r in seed_recs]

    best_seed_rec = max(seed_recs, key=lambda r: (r["metrics"]["best_val_macro_f1"], r["metrics"]["best_val_acc"]))
    best_seed_id = best_seed_rec["run_id"]
    best_ckpt_path = args.ckpt_dir / best_seed_id / "best.pt"
    assert best_ckpt_path.exists(), f"Missing best checkpoint: {best_ckpt_path}"

    # 3. Single held-out TEST evaluation of the winning seed run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    data = np.load(args.data_npz)
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).contiguous()
    y_test = torch.from_numpy(data["y_test"]).long()
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False, num_workers=2)

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model = build_m2_classifier(ckpt["arch"], num_classes=10, dropout=ckpt.get("dropout")).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_f1, test_cm = eval_test_once(model, test_loader, device, use_amp=use_amp)

    # Add extra seed rows (123, 456) and 3-seed summary row to Table 2.2
    for rec in seed_recs[1:]:
        m = rec["metrics"]
        is_winner_seed = (rec["run_id"] == best_seed_id)
        table_rows.append({
            "run_id": rec["run_id"],
            "optimizer": win_opt_label,
            "lr": win_lr_val,
            "weight_decay": rec["config"]["weight_decay"],
            "seed": rec["config"]["seed"],
            "best_val_acc": m["best_val_acc"],
            "best_val_macro_f1": m["best_val_macro_f1"],
            "steps_to_90pct": m["steps_to_90pct_best_val_acc"],
            "global_step": rec["global_step"],
            "training_time_sec": rec["training_time_sec"],
            "peak_gpu_mb": rec["peak_gpu_memory_mb"],
            "test_acc": round(test_acc, 5) if is_winner_seed else "",
            "test_macro_f1": round(test_f1, 5) if is_winner_seed else "",
            "notes": "BEST CLASSIFIER (tested once)" if is_winner_seed else "Extra seed of best setting",
        })

    # If seed 42 was the best seed, record TEST metrics on its row too
    if best_seed_id == f"{win_base_id}_s42":
        for row in table_rows:
            if row["run_id"] == best_seed_id:
                row["test_acc"] = round(test_acc, 5)
                row["test_macro_f1"] = round(test_f1, 5)
                row["notes"] = "BEST CLASSIFIER (tested once)"

    table_rows.append({
        "run_id": f"{win_base_id}_3seed_summary",
        "optimizer": f"{win_opt_label} (3-seed mean ± std)",
        "lr": win_lr_val,
        "weight_decay": best_seed_rec["config"]["weight_decay"],
        "seed": "42,123,456",
        "best_val_acc": f"{np.mean(val_accs):.5f} ± {np.std(val_accs, ddof=1):.5f}",
        "best_val_macro_f1": f"{np.mean(val_f1s):.5f} ± {np.std(val_f1s, ddof=1):.5f}",
        "steps_to_90pct": f"{np.mean(steps_90):.1f} ± {np.std(steps_90, ddof=1):.1f}",
        "global_step": "-",
        "training_time_sec": f"{np.mean(times_sec):.1f} ± {np.std(times_sec, ddof=1):.1f}",
        "peak_gpu_mb": best_seed_rec["peak_gpu_memory_mb"],
        "test_acc": round(test_acc, 5),
        "test_macro_f1": round(test_f1, 5),
        "notes": f"Best seed={best_seed_rec['config']['seed']} evaluated once on TEST",
    })

    csv_path = args.results_dir / "table_2_2_optimisers.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    # Save machine-readable summary for Steps 3, 4, 5
    best_summary = {
        "best_setting_base_id": win_base_id,
        "best_seed_run_id": best_seed_id,
        "best_ckpt_path": str(best_ckpt_path),
        "arch": "resnet_small",
        "optimizer": win_opt_key,
        "optimizer_label": win_opt_label,
        "lr": win_lr_val,
        "weight_decay": best_seed_rec["config"]["weight_decay"],
        "seeds": [42, 123, 456],
        "val_acc_mean": round(float(np.mean(val_accs)), 5),
        "val_acc_std": round(float(np.std(val_accs, ddof=1)), 5),
        "val_macro_f1_mean": round(float(np.mean(val_f1s)), 5),
        "val_macro_f1_std": round(float(np.std(val_f1s, ddof=1)), 5),
        "steps_to_90_mean": round(float(np.mean(steps_90)), 1),
        "steps_to_90_std": round(float(np.std(steps_90, ddof=1)), 1),
        "best_seed_test_acc": round(test_acc, 5),
        "best_seed_test_macro_f1": round(test_f1, 5),
        "per_class_test_acc": [round(float(test_cm[i, i] / test_cm[i].sum()), 4) for i in range(10)],
    }
    (args.results_dir / "m2_s2_best_classifier_summary.json").write_text(
        json.dumps(best_summary, indent=2), encoding="utf-8"
    )

    # 4. Figure 2a: VAL Accuracy vs Learning Rate (log scale) across all 5 optimisers
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for opt_key, opt_label, color, lr_list in OPT_META:
        lrs = [lr_val for _, lr_val in lr_list]
        accs = [sweep_records[f"m2_s2_{opt_key}_lr{lr_tag}_s42"]["metrics"]["best_val_acc"] * 100 for lr_tag, _ in lr_list]
        ax.plot(lrs, accs, marker="o", markersize=8, lw=2.3, color=color, label=opt_label)
        best_idx = int(np.argmax(accs))
        ax.scatter([lrs[best_idx]], [accs[best_idx]], s=150, facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)
        for lx, ly in zip(lrs, accs):
            ax.annotate(f"{ly:.1f}%", (lx, ly), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.2, color=color, fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate (log scale)", fontsize=10.5)
    ax.set_ylabel("Best VAL Accuracy (%)", fontsize=10.5)
    ax.set_title("Milestone 2 — Figure 2a: Best VAL Accuracy vs. Learning Rate Across Five Optimisers (SmallResNet)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(max(50, min(r["metrics"]["best_val_acc"] * 100 for r in sweep_records.values()) - 5), 95)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9.5, loc="lower left", ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "m2_fig2a_opt_lr_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. Figure 2b: Training curves of the best setting of each optimiser + 90% speed markers
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for opt_key, opt_label, color, _ in OPT_META:
        _, _, b_tag, b_lr, rec = best_per_opt[opt_key]
        h = rec["history"]
        steps = h["step"]
        vals = [v * 100 for v in h["val_acc"]]
        s90 = rec["metrics"]["steps_to_90pct_best_val_acc"]
        b_acc = rec["metrics"]["best_val_acc"] * 100

        if opt_key == win_opt_key:
            # Plot 3-seed mean & shaded spread band for winning optimiser
            common_steps = sorted(set.intersection(*(set(sr["history"]["step"]) for sr in seed_recs)))
            mat = []
            for sr in seed_recs:
                s_map = dict(zip(sr["history"]["step"], sr["history"]["val_acc"]))
                mat.append([s_map[st] * 100 for st in common_steps])
            mat = np.array(mat)
            mean_c = mat.mean(axis=0)
            std_c = mat.std(axis=0, ddof=1)
            ax.fill_between(common_steps, mean_c - std_c, mean_c + std_c, color=color, alpha=0.18)
            ax.plot(common_steps, mean_c, lw=2.6, color=color,
                    label=f"{opt_label} (lr={b_lr:g}, 3-seed) | best={np.mean(val_accs)*100:.2f}±{np.std(val_accs, ddof=1)*100:.2f}% | 90% @ {int(round(np.mean(steps_90)))} steps")
        else:
            ax.plot(steps, vals, lw=2.0, color=color,
                    label=f"{opt_label} (lr={b_lr:g}) | best={b_acc:.2f}% | 90% @ {s90} steps")

        # Mark 90% convergence point on the s42 curve
        s_map_42 = dict(zip(steps, vals))
        y90 = s_map_42.get(s90, 0.90 * b_acc)
        ax.scatter([s90], [y90], s=65, color=color, edgecolor="white", linewidth=1.2, zorder=6)
        ax.vlines(s90, ymin=30, ymax=y90, colors=color, linestyles=":", alpha=0.55, lw=1.2)

    ax.set_xlabel("Training Steps", fontsize=10.5)
    ax.set_ylabel("VAL Accuracy (%)", fontsize=10.5)
    ax.set_ylim(30, 95)
    ax.set_title("Milestone 2 — Figure 2b: VAL Accuracy Curves & Speed-to-90% Markers (Best LR per Optimiser)", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3, loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "m2_fig2b_opt_best_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Print clean summary table
    print("\n=== TABLE 2.2: STEP 2 OPTIMISER COMPARISON (15 SWEEP RUNS + 3-SEED WINNER) ===")
    print(f"{'Optimiser':16s} | {'LR':>6s} | {'VAL Acc':>8s} | {'VAL F1':>8s} | {'Steps->90%':>10s} | {'Time(s)':>7s}")
    print("-" * 70)
    for opt_key, opt_label, _, lr_list in OPT_META:
        for lr_tag, lr_val in lr_list:
            rec = sweep_records[f"m2_s2_{opt_key}_lr{lr_tag}_s42"]
            m = rec["metrics"]
            mark = " *" if rec["run_id"] == best_per_opt[opt_key][4]["run_id"] else ""
            print(f"{opt_label:16s} | {lr_val:6g} | {m['best_val_acc']*100:7.2f}% | {m['best_val_macro_f1']*100:7.2f}% | {m['steps_to_90pct_best_val_acc']:10d} | {rec['training_time_sec']:7.1f}{mark}")

    print("\n=== 3-SEED SUMMARY & SINGLE HELD-OUT TEST EVALUATION (BEST CLASSIFIER) ===")
    print(f"Winning Setting : {win_opt_label} (lr={win_lr_val}, wd={best_seed_rec['config']['weight_decay']})")
    print(f"3-Seed VAL Acc  : {np.mean(val_accs)*100:.2f}% ± {np.std(val_accs, ddof=1)*100:.2f}%  (seeds: {[round(v*100,2) for v in val_accs]})")
    print(f"3-Seed VAL F1   : {np.mean(val_f1s)*100:.2f}% ± {np.std(val_f1s, ddof=1)*100:.2f}%  (seeds: {[round(v*100,2) for v in val_f1s]})")
    print(f"Best Seed Run   : {best_seed_id}")
    print(f"HELD-OUT TEST   : Acc = {test_acc*100:.2f}% | Macro-F1 = {test_f1*100:.2f}%")
    print("\nSaved table_2_2_optimisers.csv, m2_s2_best_classifier_summary.json, m2_fig2a & m2_fig2b!")


if __name__ == "__main__":
    main()
