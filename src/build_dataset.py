# src/build_dataset.py
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split

ImageFile.LOAD_TRUNCATED_IMAGES = False

# Official Team 6 Assignment Card
TEAM6_CLASSES = [
    (0, "n01795545", "black grouse"),
    (1, "n01877812", "wallaby"),
    (2, "n02066245", "grey whale"),
    (3, "n02094433", "Yorkshire terrier"),
    (4, "n02095314", "wire-haired fox terrier"),
    (5, "n02814533", "beach wagon"),
    (6, "n03404251", "fur coat"),
    (7, "n04252077", "snowmobile"),
    (8, "n04525305", "vending machine"),
    (9, "n07613480", "trifle"),
]

WNID_TO_LABEL = {wnid: lbl for lbl, wnid, _ in TEAM6_CLASSES}
LABEL_TO_NAME = {lbl: name for lbl, _, name in TEAM6_CLASSES}

# Add any offensive or corrupted filenames here if discovered later (keeps dataset reproducible)
EXCLUDED_FILENAMES = set()

SEED = 42
IMG_SIZE = 64


def preprocess_image(img_path: Path):
    """
    Deterministic preprocessing:
    1. Open image and record original colour mode.
    2. Convert non-RGB (L, CMYK, RGBA, P, etc.) to RGB.
    3. Center-crop to square min(W, H) x min(W, H) to preserve aspect ratio.
    4. Resize to 64x64 using Bicubic interpolation.
    """
    with Image.open(img_path) as img:
        orig_mode = img.mode
        converted_from = None
        if orig_mode != "RGB":
            converted_from = orig_mode
            img = img.convert("RGB")
        else:
            img.load()

        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.uint8)

        if arr.shape != (IMG_SIZE, IMG_SIZE, 3):
            raise ValueError(f"Unexpected shape {arr.shape}")

    return arr, converted_from


def load_val_ground_truth(csv_path: Path):
    """Parse Kaggle's LOC_val_solution.csv -> {ImageId: wnid}."""
    gt = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["ImageId"].strip()
            wnid = row["PredictionString"].strip().split()[0]
            if wnid in WNID_TO_LABEL:
                gt[img_id] = wnid
    return gt


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_split_csv(path: Path, records: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def save_fig1_examples(X_train: np.ndarray, y_train: np.ndarray, out_path: Path, n_per_class: int = 8):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.4, 10 * 1.4))
    rng = np.random.default_rng(SEED)

    for lbl, wnid, name in TEAM6_CLASSES:
        idxs = np.where(y_train == lbl)[0]
        chosen = rng.choice(idxs, size=n_per_class, replace=False)
        for col, idx in enumerate(chosen):
            ax = axes[lbl, col]
            ax.imshow(X_train[idx])
            ax.axis("off")
            if col == 0:
                ax.set_title(f"{lbl}: {name}", fontsize=9, loc="left", pad=2)

    plt.suptitle("Team 6 — Preprocessed 64x64 RGB Examples (TRAIN)", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Build Team 6 64x64 ImageNet subset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/kaggle/input/imagenet-object-localization-challenge"),
        help="Path to raw ILSVRC-2012 root containing ILSVRC/ and LOC_val_solution.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("./output_team6"))
    args = parser.parse_args()

    train_root = args.data_dir / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_root = args.data_dir / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val_csv = args.data_dir / "LOC_val_solution.csv"

    assert train_root.exists(), f"Missing train dir: {train_root}"
    assert val_root.exists(), f"Missing val dir: {val_root}"
    assert val_csv.exists(), f"Missing val ground truth CSV: {val_csv}"

    # Track per-class conversion / rejection stats for Table 1.1
    converted_per_class = {lbl: Counter() for lbl, _, _ in TEAM6_CLASSES}
    rejected_per_class = {lbl: Counter() for lbl, _, _ in TEAM6_CLASSES}

    # 1. Process raw training images (will be split 90% TRAIN / 10% VAL)
    raw_train_imgs = []
    raw_train_labels = []
    raw_train_meta = []

    for lbl, wnid, name in TEAM6_CLASSES:
        cls_dir = train_root / wnid
        files = sorted(cls_dir.glob("*.JPEG"))
        print(f"[TRAIN+VAL] Class {lbl} ({wnid} - {name}): {len(files)} raw files")

        for fp in files:
            if fp.name in EXCLUDED_FILENAMES:
                rejected_per_class[lbl]["manually_excluded"] += 1
                continue
            try:
                arr, conv = preprocess_image(fp)
                if conv is not None:
                    converted_per_class[lbl][conv] += 1
                raw_train_imgs.append(arr)
                raw_train_labels.append(lbl)
                raw_train_meta.append({"filename": fp.name, "wnid": wnid, "label": lbl})
            except Exception as e:
                rejected_per_class[lbl][type(e).__name__] += 1

    raw_train_imgs = np.stack(raw_train_imgs, axis=0)
    raw_train_labels = np.array(raw_train_labels, dtype=np.int64)

    # Stratified 90/10 split into TRAIN and VAL
    all_indices = np.arange(len(raw_train_labels))
    train_idx, val_idx = train_test_split(
        all_indices,
        test_size=0.10,
        stratify=raw_train_labels,
        random_state=SEED,
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    X_train, y_train = raw_train_imgs[train_idx], raw_train_labels[train_idx]
    X_val, y_val = raw_train_imgs[val_idx], raw_train_labels[val_idx]

    train_records = [
        {"array_idx": i, **raw_train_meta[orig_i]} for i, orig_i in enumerate(train_idx)
    ]
    val_records = [
        {"array_idx": i, **raw_train_meta[orig_i]} for i, orig_i in enumerate(val_idx)
    ]

    # Stratified 10% labeled subset of TRAIN (drawn once, fixed seed, reused in M1 & M2)
    train_rel_indices = np.arange(len(y_train))
    _, train_10pct_idx = train_test_split(
        train_rel_indices,
        test_size=0.10,
        stratify=y_train,
        random_state=SEED,
    )
    train_10pct_idx = np.sort(train_10pct_idx)
    train_10pct_records = [train_records[i] for i in train_10pct_idx]

    # 2. Process official ILSVRC-2012 validation images -> TEST (50 per class = 500)
    val_gt = load_val_ground_truth(val_csv)
    X_test_list, y_test_list, test_records = [], [], []

    for img_id in sorted(val_gt.keys()):
        wnid = val_gt[img_id]
        lbl = WNID_TO_LABEL[wnid]
        fp = val_root / f"{img_id}.JPEG"
        if fp.name in EXCLUDED_FILENAMES:
            rejected_per_class[lbl]["manually_excluded"] += 1
            continue
        try:
            arr, conv = preprocess_image(fp)
            if conv is not None:
                converted_per_class[lbl][conv] += 1
            test_records.append(
                {"array_idx": len(X_test_list), "filename": fp.name, "wnid": wnid, "label": lbl}
            )
            X_test_list.append(arr)
            y_test_list.append(lbl)
        except Exception as e:
            rejected_per_class[lbl][type(e).__name__] += 1

    X_test = np.stack(X_test_list, axis=0)
    y_test = np.array(y_test_list, dtype=np.int64)

    # 3. Compute normalization stats on TRAIN ONLY (images scaled to [0, 1])
    train_float = X_train.astype(np.float32) / 255.0
    train_mean = train_float.mean(axis=(0, 1, 2)).tolist()
    train_std = train_float.std(axis=(0, 1, 2)).tolist()

    # 4. Save single array file (for Drive/Colab)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / "team6_imagenet64.npz"
    np.savez(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_10pct_idx=train_10pct_idx,
    )
    npz_hash = sha256_file(npz_path)

    # 5. Save split index files (commit these to GitHub)
    splits_dir = args.out_dir / "splits"
    save_split_csv(splits_dir / "train_index.csv", train_records)
    save_split_csv(splits_dir / "val_index.csv", val_records)
    save_split_csv(splits_dir / "test_index.csv", test_records)
    save_split_csv(splits_dir / "train_10pct_index.csv", train_10pct_records)

    # 6. Build Table 1.1 CSV
    table_rows = []
    for lbl, wnid, name in TEAM6_CLASSES:
        n_tr = int((y_train == lbl).sum())
        n_tr10 = int((y_train[train_10pct_idx] == lbl).sum())
        n_va = int((y_val == lbl).sum())
        n_te = int((y_test == lbl).sum())
        conv_str = (
            "; ".join(f"{k}:{v}" for k, v in sorted(converted_per_class[lbl].items()))
            or "None"
        )
        rej_str = (
            "; ".join(f"{k}:{v}" for k, v in sorted(rejected_per_class[lbl].items()))
            or "None"
        )
        table_rows.append(
            {
                "label": lbl,
                "wnid": wnid,
                "class_name": name,
                "train_count": n_tr,
                "train_10pct_count": n_tr10,
                "val_count": n_va,
                "test_count": n_te,
                "converted_to_rgb": conv_str,
                "rejected": rej_str,
            }
        )

    results_dir = args.out_dir / "results"
    save_split_csv(results_dir / "table_1_1_dataset.csv", table_rows)

    stats = {
        "seed": SEED,
        "image_size": IMG_SIZE,
        "preprocessing": "Convert non-RGB to RGB -> Center crop to min(W,H) -> Bicubic resize to 64x64",
        "splits": {
            "train": int(len(y_train)),
            "train_10pct": int(len(train_10pct_idx)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "train_channel_mean_0_1": train_mean,
        "train_channel_std_0_1": train_std,
        "npz_sha256": npz_hash,
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
    }
    with open(results_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # 7. Generate Figure 1
    save_fig1_examples(X_train, y_train, results_dir / "figures" / "fig1_class_examples.png")

    print("\n=== DONE ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
