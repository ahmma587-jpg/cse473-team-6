import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from models import ConvAutoencoder
from train_cls import build_classifier


def _read_data_lines(csv_path: Path):
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines[1:]


def test_splits_counts_and_zero_leakage():
    splits_dir = REPO_ROOT / "splits"
    tr = set(_read_data_lines(splits_dir / "train_index.csv"))
    tr10 = set(_read_data_lines(splits_dir / "train_10pct_index.csv"))
    va = set(_read_data_lines(splits_dir / "val_index.csv"))
    te = set(_read_data_lines(splits_dir / "test_index.csv"))

    assert len(tr) == 11274
    assert len(tr10) == 1128
    assert len(va) == 1253
    assert len(te) == 500
    assert tr10.issubset(tr), "10% train split must be a strict subset of 100% train split"
    assert tr.isdisjoint(va), "Leakage between TRAIN and VAL"
    assert tr.isdisjoint(te), "Leakage between TRAIN and TEST"
    assert va.isdisjoint(te), "Leakage between VAL and TEST"


def test_autoencoder_forward_shapes_and_range():
    x = torch.rand(2, 3, 64, 64)
    for latent_dim in (64, 128, 256):
        model = ConvAutoencoder(latent_dim=latent_dim)
        recon, z = model(x)
        assert recon.shape == (2, 3, 64, 64)
        assert z.shape == (2, latent_dim)
        assert recon.min().item() >= 0.0 and recon.max().item() <= 1.0


def test_scratch_classifier_forward_shape():
    model = build_classifier("scratch_cnn", num_classes=10)
    out = model(torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 10)


def test_milestone1_required_artifacts_exist():
    results_dir = REPO_ROOT / "results"
    required_files = [
        results_dir / "predictions.md",
        results_dir / "checkpoints.csv",
        results_dir / "table_1_1_dataset.csv",
        results_dir / "table_1_2_autoencoder.csv",
        results_dir / "table_1_3_classification.csv",
        results_dir / "latent_analysis_summary.json",
        results_dir / "test_evaluation_summary.json",
        results_dir / "figures" / "fig1_class_examples.png",
        results_dir / "figures" / "fig2_ae_training_curves.png",
        results_dir / "figures" / "fig3_ae_reconstructions.png",
        results_dir / "figures" / "fig4a_latent_tsne.png",
        results_dir / "figures" / "fig4b_latent_traversals.png",
        results_dir / "figures" / "fig4c_latent_interpolations.png",
        results_dir / "figures" / "fig4d_overlap_examples.png",
        results_dir / "figures" / "fig5_cls_comparison.png",
        results_dir / "figures" / "fig6_confusion_matrices.png",
        results_dir / "figures" / "fig7_cls_learning_curves.png",
    ]
    for f in required_files:
        assert f.exists() and f.stat().st_size > 0, f"Missing or empty artifact: {f}"

    run_jsons = list((results_dir / "runs").glob("*.json"))
    assert len(run_jsons) == 14, f"Expected 14 run logs (4 AE + 10 CLS), found {len(run_jsons)}"
    for rj in run_jsons:
        data = json.loads(rj.read_text(encoding="utf-8"))
        assert "run_id" in data and "commit_hash" in data and "metrics" in data
