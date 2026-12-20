import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from m2_generate_ae import (
    CLASS_NAMES,
    decode_latents_u8,
    encode_images,
    fit_ledoit_wolf_cholesky,
    sample_gaussian,
)
from m2_models import build_m2_classifier
from train_m2_cls import build_optimizer, evaluate_val, preprocess_m2_batch
from utils import (
    count_parameters,
    get_git_commit_hash,
    get_gpu_name,
    save_run_record,
    set_seed,
    sha256_file,
    upsert_checkpoint_manifest,
)


@torch.no_grad()
def eval_test_once(model, loader, device, use_amp: bool = True):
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


def generate_10pct_synthetic_dataset(ae_ckpt_path: Path, X_tr10_nhwc: np.ndarray, y_tr10: np.ndarray, device, seed: int = 42):
    """
    Strict 10% label budget (Slide 37):
    Fit per-class Ledoit-Wolf Gaussians ONLY on the 10% labelled subset codes (~88-117/class),
    then generate exactly 1 synthetic image per labelled real image per class (1,128 total).
    """
    rng = np.random.default_rng(seed)
    from models import ConvAutoencoder

    ckpt = torch.load(ae_ckpt_path, map_location=device, weights_only=False)
    ae = ConvAutoencoder(latent_dim=ckpt["latent_dim"]).to(device)
    ae.load_state_dict(ckpt["model_state_dict"])
    ae.eval()

    Z_10 = encode_images(ae, X_tr10_nhwc, device)
    Z_syn_list, y_syn_list, shrinkages = [], [], {}

    for c in range(10):
        Zc = Z_10[y_tr10 == c]
        n_c = len(Zc)
        mu_c, L_c, sh_c = fit_ledoit_wolf_cholesky(Zc)
        shrinkages[CLASS_NAMES[c]] = round(sh_c, 5)
        Z_syn_list.append(sample_gaussian(mu_c, L_c, n_c, rng))
        y_syn_list.append(np.full(n_c, c, dtype=np.int64))

    Z_syn = np.concatenate(Z_syn_list, axis=0)
    y_syn = np.concatenate(y_syn_list, axis=0)
    X_syn_nchw = decode_latents_u8(ae, Z_syn, device)  # uint8 (1128, 3, 64, 64)

    del ae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"Generated {len(X_syn_nchw)} synthetic images from 10%-fitted Ledoit-Wolf Gaussians "
        f"(mean shrinkage={np.mean(list(shrinkages.values())):.4f})"
    )
    return X_syn_nchw, torch.from_numpy(y_syn).long(), shrinkages


def train_single_s5_run(
    run_id: str,
    ratio: int,
    seed: int,
    X_train_nchw: torch.Tensor,
    y_train: torch.Tensor,
    val_loader: DataLoader,
    test_loader: DataLoader,
    opt_name: str,
    lr: float,
    wd: float,
    ckpt_dir: Path,
    results_dir: Path,
    device,
    max_steps: int = 4000,
    warmup_steps: int = 200,
    eval_every: int = 89,
    patience: int = 12,
    min_steps: int = 1500,
    batch_size: int = 128,
):
    run_json = results_dir / "runs" / f"{run_id}.json"
    run_ckpt_dir = ckpt_dir / run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_ckpt_dir / "best.pt"

    if run_json.exists() and best_ckpt_path.exists():
        print(f"[{run_id}] Already completed -> loading saved record.")
        return json.loads(run_json.read_text(encoding="utf-8"))

    set_seed(seed)
    use_amp = torch.cuda.is_available()

    train_loader = DataLoader(
        TensorDataset(X_train_nchw, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    model = build_m2_classifier("resnet_small", num_classes=10, dropout=0.0).to(device)
    optimizer = build_optimizer(opt_name, model.parameters(), lr=lr, weight_decay=wd)

    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    global_step = 0
    total_train_sec = 0.0
    peak_gpu_mb = 0.0
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_step = 0
    no_improve = 0
    stopped_early = False
    history = {"step": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    win_loss, win_correct, win_total, eval_count = 0.0, 0, 0, 0
    commit_hash = get_git_commit_hash()
    gpu_name = get_gpu_name()
    n_params = count_parameters(model)

    print(f"=== Starting {run_id} | ratio={ratio} | N_train={len(X_train_nchw)} | seed={seed} | {opt_name} lr={lr} ===")
    t_start = time.perf_counter()

    while global_step < max_steps and not stopped_early:
        model.train()
        for x_u8, y in train_loader:
            if global_step >= max_steps:
                break
            x = preprocess_m2_batch(x_u8, device, augment=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            bs = y.size(0)
            win_loss += loss.item() * bs
            win_correct += (logits.argmax(dim=1) == y).sum().item()
            win_total += bs

            if global_step % eval_every == 0 or global_step == max_steps:
                total_train_sec += time.perf_counter() - t_start
                tr_loss = win_loss / max(1, win_total)
                tr_acc = win_correct / max(1, win_total)
                win_loss, win_correct, win_total = 0.0, 0, 0

                val_loss, val_acc, val_f1 = evaluate_val(model, val_loader, device, use_amp=use_amp)
                eval_count += 1

                if torch.cuda.is_available():
                    peak_gpu_mb = max(peak_gpu_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))

                history["step"].append(global_step)
                history["train_loss"].append(round(tr_loss, 5))
                history["train_acc"].append(round(tr_acc, 5))
                history["val_loss"].append(round(val_loss, 5))
                history["val_acc"].append(round(val_acc, 5))
                history["val_macro_f1"].append(round(val_f1, 5))

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_step = global_step
                    no_improve = 0
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "arch": "resnet_small",
                            "ratio": ratio,
                            "seed": seed,
                            "step": global_step,
                            "val_acc": best_val_acc,
                            "val_macro_f1": best_val_f1,
                        },
                        best_ckpt_path,
                    )
                else:
                    if global_step >= min_steps:
                        no_improve += 1

                if eval_count == 1 or eval_count % 5 == 0 or global_step == max_steps:
                    print(
                        f"  Step {global_step:4d}/{max_steps} | tr_acc={tr_acc:.4f} | val_acc={val_acc:.4f} "
                        f"| val_f1={val_f1:.4f} | best_f1={best_val_f1:.4f} | time={total_train_sec:.1f}s"
                    )

                if global_step >= min_steps and no_improve >= patience:
                    print(f"  [{run_id}] Early stop @ step {global_step} (best_f1={best_val_f1:.4f} @ step {best_step})")
                    stopped_early = True
                    break

                model.train()
                t_start = time.perf_counter()

    # Load best VAL checkpoint and evaluate ONCE on held-out TEST
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_acc, test_f1 = eval_test_once(model, test_loader, device, use_amp=use_amp)

    record = {
        "run_id": run_id,
        "task": "m2_step5_usefulness",
        "arch": "resnet_small",
        "regime": "10pct",
        "synthetic_ratio": ratio,
        "generator_used": "Plain Autoencoder (ae_run3_lat256, lower FID=234.57)" if ratio == 1 else "None",
        "train_samples": int(len(X_train_nchw)),
        "member": "Ahmed Mohamed (ahmma587-jpg)",
        "commit_hash": commit_hash,
        "gpu": gpu_name,
        "config": {
            "optimizer": opt_name,
            "lr": lr,
            "weight_decay": wd,
            "max_steps": max_steps,
            "warmup_steps": warmup_steps,
            "eval_every": eval_every,
            "patience": patience,
            "min_steps": min_steps,
            "batch_size": batch_size,
            "augment": "RandomHorizontalFlip",
            "seed": seed,
        },
        "trainable_parameters": n_params,
        "global_step": global_step,
        "stopped_early": stopped_early,
        "training_time_sec": round(total_train_sec, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "metrics": {
            "best_val_acc": round(best_val_acc, 5),
            "best_val_macro_f1": round(best_val_f1, 5),
            "best_step": best_step,
            "test_acc": round(test_acc, 5),
            "test_macro_f1": round(test_f1, 5),
        },
        "history": history,
    }
    save_run_record(run_json, record)

    ckpt_hash = sha256_file(best_ckpt_path)
    upsert_checkpoint_manifest(
        results_dir / "checkpoints.csv",
        {
            "run_id": run_id,
            "model_type": f"m2_s5_r{ratio}",
            "drive_path": str(best_ckpt_path),
            "sha256": ckpt_hash,
            "val_metric_name": "best_val_macro_f1",
            "val_metric_value": f"{best_val_f1:.5f}",
            "commit_hash": commit_hash,
        },
    )
    print(f"DONE {run_id} | VAL Acc={best_val_acc*100:.2f}% F1={best_val_f1*100:.2f}% | TEST Acc={test_acc*100:.2f}% F1={test_f1*100:.2f}% | Time={total_train_sec:.1f}s\n")
    return record


def plot_fig8_usefulness(r0_recs: list, r1_recs: list, out_path: Path):
    """Required Figure 8: Accuracy & Macro-F1 at Ratio 0 vs Ratio 1 with 3-seed spread."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    panels = [
        ("VAL Performance (3 Seeds)", "best_val_acc", "best_val_macro_f1"),
        ("Held-Out TEST Performance (3 Seeds)", "test_acc", "test_macro_f1"),
    ]

    for ax, (title, k_acc, k_f1) in zip(axes, panels):
        r0_acc = [r["metrics"][k_acc] * 100 for r in r0_recs]
        r1_acc = [r["metrics"][k_acc] * 100 for r in r1_recs]
        r0_f1 = [r["metrics"][k_f1] * 100 for r in r0_recs]
        r1_f1 = [r["metrics"][k_f1] * 100 for r in r1_recs]

        x = np.array([0.0, 1.0])
        w = 0.30

        m0_a, s0_a = np.mean(r0_acc), np.std(r0_acc, ddof=1)
        m1_a, s1_a = np.mean(r1_acc), np.std(r1_acc, ddof=1)
        m0_f, s0_f = np.mean(r0_f1), np.std(r0_f1, ddof=1)
        m1_f, s1_f = np.mean(r1_f1), np.std(r1_f1, ddof=1)

        bars_a = ax.bar(x - w / 2, [m0_a, m1_a], width=w, yerr=[s0_a, s1_a], capsize=5,
                        color=["#1B365D", "#EA580C"], alpha=0.88, edgecolor="#0F172A", lw=1.0, label="Top-1 Accuracy")
        bars_f = ax.bar(x + w / 2, [m0_f, m1_f], width=w, yerr=[s0_f, s1_f], capsize=5,
                        color=["#60A5FA", "#FDBA74"], alpha=0.90, edgecolor="#0F172A", lw=1.0, label="Macro-F1")

        # Overlay individual seed dots
        jitter = [-0.04, 0.0, 0.04]
        for vals, cx in [(r0_acc, 0.0 - w / 2), (r1_acc, 1.0 - w / 2), (r0_f1, 0.0 + w / 2), (r1_f1, 1.0 + w / 2)]:
            ax.scatter([cx + j for j in jitter], vals, color="#111827", s=28, zorder=6)

        for bar, mean_v, std_v in [
            (bars_a[0], m0_a, s0_a), (bars_a[1], m1_a, s1_a),
            (bars_f[0], m0_f, s0_f), (bars_f[1], m1_f, s1_f),
        ]:
            ax.text(bar.get_x() + bar.get_width() / 2, mean_v + std_v + 1.2,
                    f"{mean_v:.1f}±{std_v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

        gap_f1 = m1_f - m0_f
        max_std_f1 = max(s0_f, s1_f)
        verdict = "REAL DIFFERENCE" if abs(gap_f1) > max_std_f1 else "STATISTICAL TIE"
        ax.set_title(f"{title}\n(Macro-F1 Δ = {gap_f1:+.2f}%, max std = {max_std_f1:.2f}% → {verdict})", fontsize=10.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Ratio 0\n(1,128 Real Only)", "Ratio 1\n(1,128 Real + 1,128 Gen)"], fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(30, min(100, max(r0_acc + r1_acc + r0_f1 + r1_f1) + 12))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Milestone 2 — Figure 8: Usefulness of Generated Images at 10% Labels (SmallResNet + Adam, 3 Seeds)", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Milestone 2 Step 5: Usefulness test (Ratio 0 vs Ratio 1 at 10% labels).")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--ae-ckpt", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--ratios", type=str, default="0,1")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s2 = json.loads((args.results_dir / "m2_s2_best_classifier_summary.json").read_text(encoding="utf-8"))
    opt_name, lr, wd = s2["optimizer"], s2["lr"], s2["weight_decay"]

    data = np.load(args.data_npz)
    idx10 = data["train_10pct_idx"]
    X_tr10_nhwc = data["X_train"][idx10]
    y_tr10_np = data["y_train"][idx10]
    X_tr10_nchw = torch.from_numpy(X_tr10_nhwc).permute(0, 3, 1, 2).contiguous()
    y_tr10 = torch.from_numpy(y_tr10_np).long()

    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).contiguous()
    y_val = torch.from_numpy(data["y_val"]).long()
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).contiguous()
    y_test = torch.from_numpy(data["y_test"]).long()

    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    selected_ratios = [int(x.strip()) for x in args.ratios.split(",")]
    seeds = [42, 123, 456]

    if 0 in selected_ratios:
        for s in seeds:
            train_single_s5_run(
                f"m2_s5_r0_s{s}", 0, s, X_tr10_nchw, y_tr10,
                val_loader, test_loader, opt_name, lr, wd,
                args.ckpt_dir, args.results_dir, device
            )

    if 1 in selected_ratios:
        X_syn_nchw, y_syn, shrinkages = generate_10pct_synthetic_dataset(args.ae_ckpt, X_tr10_nhwc, y_tr10_np, device, seed=42)
        (args.results_dir / "m2_s5_10pct_gaussian_info.json").write_text(
            json.dumps({
                "generator": "Plain Autoencoder (ae_run3_lat256, lower FID=234.57)",
                "fitted_on": "10% labelled subset only (1,128 images)",
                "generated_count": int(len(X_syn_nchw)),
                "per_class_shrinkage": shrinkages,
            }, indent=2), encoding="utf-8"
        )
        X_r1_nchw = torch.cat([X_tr10_nchw, X_syn_nchw], dim=0)
        y_r1 = torch.cat([y_tr10, y_syn], dim=0)
        for s in seeds:
            train_single_s5_run(
                f"m2_s5_r1_s{s}", 1, s, X_r1_nchw, y_r1,
                val_loader, test_loader, opt_name, lr, wd,
                args.ckpt_dir, args.results_dir, device
            )

    # If all 6 runs exist, build Table 2.4 & Figure 8
    r0_files = [args.results_dir / "runs" / f"m2_s5_r0_s{s}.json" for s in seeds]
    r1_files = [args.results_dir / "runs" / f"m2_s5_r1_s{s}.json" for s in seeds]
    if all(p.exists() for p in r0_files + r1_files):
        r0_recs = [json.loads(p.read_text(encoding="utf-8")) for p in r0_files]
        r1_recs = [json.loads(p.read_text(encoding="utf-8")) for p in r1_files]

        def summarize(label, recs):
            va = [r["metrics"]["best_val_acc"] for r in recs]
            vf = [r["metrics"]["best_val_macro_f1"] for r in recs]
            ta = [r["metrics"]["test_acc"] for r in recs]
            tf = [r["metrics"]["test_macro_f1"] for r in recs]
            tm = [r["training_time_sec"] for r in recs]
            return {
                "setting": label,
                "train_images": recs[0]["train_samples"],
                "val_acc_mean": round(float(np.mean(va)), 5),
                "val_acc_std": round(float(np.std(va, ddof=1)), 5),
                "val_macro_f1_mean": round(float(np.mean(vf)), 5),
                "val_macro_f1_std": round(float(np.std(vf, ddof=1)), 5),
                "test_acc_mean": round(float(np.mean(ta)), 5),
                "test_acc_std": round(float(np.std(ta, ddof=1)), 5),
                "test_macro_f1_mean": round(float(np.mean(tf)), 5),
                "test_macro_f1_std": round(float(np.std(tf, ddof=1)), 5),
                "avg_time_sec": round(float(np.mean(tm)), 1),
            }

        row0 = summarize("Ratio 0 (10% Real Only)", r0_recs)
        row1 = summarize("Ratio 1 (10% Real + 1x Plain AE Gen)", r1_recs)

        csv_path = args.results_dir / "table_2_4_usefulness.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row0.keys()))
            w.writeheader()
            w.writerows([row0, row1])

        fig_path = args.results_dir / "figures" / "m2_fig8_usefulness.png"
        plot_fig8_usefulness(r0_recs, r1_recs, fig_path)

        val_gap = (row1["val_macro_f1_mean"] - row0["val_macro_f1_mean"]) * 100
        val_max_std = max(row0["val_macro_f1_std"], row1["val_macro_f1_std"]) * 100
        test_gap = (row1["test_macro_f1_mean"] - row0["test_macro_f1_mean"]) * 100
        test_max_std = max(row0["test_macro_f1_std"], row1["test_macro_f1_std"]) * 100

        print("\n=== TABLE 2.4: USEFULNESS OF GENERATED IMAGES AT 10% LABELS (3 SEEDS) ===")
        for row in (row0, row1):
            print(
                f"{row['setting']:38s} | N={row['train_images']:4d} | "
                f"VAL Acc={row['val_acc_mean']*100:.2f}±{row['val_acc_std']*100:.2f}% | "
                f"VAL F1={row['val_macro_f1_mean']*100:.2f}±{row['val_macro_f1_std']*100:.2f}% | "
                f"TEST Acc={row['test_acc_mean']*100:.2f}±{row['test_acc_std']*100:.2f}% | "
                f"TEST F1={row['test_macro_f1_mean']*100:.2f}±{row['test_macro_f1_std']*100:.2f}%"
            )
        print(f"\nVAL Macro-F1 Gap  : {val_gap:+.2f}% vs max std {val_max_std:.2f}% -> {'REAL DIFFERENCE' if abs(val_gap) > val_max_std else 'STATISTICAL TIE'}")
        print(f"TEST Macro-F1 Gap : {test_gap:+.2f}% vs max std {test_max_std:.2f}% -> {'REAL DIFFERENCE' if abs(test_gap) > test_max_std else 'STATISTICAL TIE'}")
        print(f"Saved {csv_path} and {fig_path}!")


if __name__ == "__main__":
    main()
