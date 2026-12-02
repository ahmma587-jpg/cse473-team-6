# CSE473 — Team T38 (Milestone 1: Unsupervised Representations & Classification)

**Author:** Ahmed Mohamed (`ahmma587-jpg`)  
**Dataset:** 10-class ImageNet-64 subset (Team T38) — 13,027 images total (`64x64x3` RGB)  
**Hardware:** Google Colab NVIDIA Tesla T4 GPU

---

## 1. Repository Structure

```text
cse473-team-t38/
├── src/
│   ├── build_dataset.py      # Step 1: Build stratified splits, NPZ archive, Table 1.1 & Fig 1
│   ├── utils.py              # Seeding, run-record JSON logging, SHA-256 checkpoint manifest
│   ├── models.py             # ConvEncoder, ConvDecoder, ConvAutoencoder
│   ├── train_ae.py           # Step 2: Resumable AE trainer (4 runs)
│   ├── summarize_ae.py       # Step 2: Generates Table 1.2, Fig 2, and Fig 3
│   ├── analyze_latent.py     # Step 3: t-SNE, 5-NN overlap, traversals, interpolations (Fig 4a-4d)
│   ├── train_cls.py          # Step 4: Trains all 5 classifiers at 100% and 10% labels (VAL only)
│   └── evaluate_cls.py       # Step 4: Single held-out TEST evaluation, Table 1.3 & Figs 5-7
├── splits/                   # Fixed stratified split CSV indices (TRAIN / 10% TRAIN / VAL / TEST)
├── results/
│   ├── predictions.md        # Pre-registered hypotheses committed before training
│   ├── checkpoints.csv       # SHA-256 manifest of Drive-hosted best checkpoints
│   ├── runs/                 # Per-run JSON logs (4 AE + 10 Classification runs)
│   ├── figures/              # Figures 1 through 7
│   ├── table_1_1_dataset.csv
│   ├── table_1_2_autoencoder.csv
│   ├── table_1_3_classification.csv
│   ├── latent_analysis_summary.json
│   └── test_evaluation_summary.json
└── tests/
    └── test_m1.py            # Automated split-integrity, model-shape, and artifact tests
```

---

## 2. Dataset Summary (Table 1.1)

| Label | WNID | Class Name | TRAIN (100%) | TRAIN (10%) | VAL | TEST |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | `n01795545` | black grouse | 1,170 | 117 | 130 | 50 |
| 1 | `n01877812` | wallaby | 1,170 | 117 | 130 | 50 |
| 2 | `n02066245` | grey whale | 1,035 | 104 | 115 | 50 |
| 3 | `n02094433` | Yorkshire terrier | 1,170 | 117 | 130 | 50 |
| 4 | `n02095314` | wire-haired fox terrier | 879 | 88 | 98 | 50 |
| 5 | `n02814533` | beach wagon | 1,170 | 117 | 130 | 50 |
| 6 | `n03404251` | fur coat | 1,170 | 117 | 130 | 50 |
| 7 | `n04252077` | snowmobile | 1,170 | 117 | 130 | 50 |
| 8 | `n04525305` | vending machine | 1,170 | 117 | 130 | 50 |
| 9 | `n07613480` | trifle | 1,170 | 117 | 130 | 50 |
| **Total** | | **10 classes** | **11,274** | **1,128** | **1,253** | **500** |

---

## 3. Key Results

### Step 2 — Convolutional Autoencoder (Table 1.2)
| Run ID | Latent Dim | Denoising | Params | Best VAL MSE | Time (s) | Chosen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ae_run1_default_lat128` | 128 | Off | 2,132,515 | 0.010773 | 120.0 | |
| `ae_run2_lat64` | 64 | Off | 1,608,163 | 0.014598 | 120.5 | |
| `ae_run3_lat256` | 256 | Off | 3,181,219 | **0.009276** | 124.3 | **YES** |
| `ae_run4_denoise_lat128` | 128 | On (`sigma=0.15`) | 2,132,515 | 0.010912 | 123.4 | |

### Step 3 — Latent Space Inspection (`ae_run3_lat256`)
- **5-NN Same-Class Rate (VAL):** `22.04%` (vs. `10%` chance), indicating background/colour-dominated clustering rather than strict semantic separation.
- **Most Overlapping Class Pair:** `0: black grouse` & `1: wallaby` (342 cross-class 5-NN edges), driven by shared green grass / brown earth backgrounds.
- **Traversals & Interpolations:** Individual latent dimensions induce subtle global lighting/colour shifts (entangled representation), while cross-class interpolations transition smoothly in background colour with blurry midpoints.

### Step 4 — Classification Comparison on Held-Out TEST Set (Table 1.3)
| Model | 100% VAL Acc | 100% TEST Acc | 100% TEST F1 | 10% VAL Acc | 10% TEST Acc | 10% TEST F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Probe (Frozen AE) | 48.92% | 48.20% | 47.46% | 40.06% | 37.00% | 36.21% |
| MLP Probe (Frozen AE) | 59.14% | 56.20% | 56.30% | 44.05% | 43.60% | 43.11% |
| Fine-tuned AE Encoder | 74.62% | 70.00% | 69.82% | 51.56% | 49.40% | 48.93% |
| Supervised CNN (Scratch) | 79.65% | 77.20% | 77.10% | 60.65% | 55.60% | 55.48% |
| Pretrained ResNet-18 | **98.40%** | **97.80%** | **97.80%** | **96.33%** | **95.60%** | **95.60%** |

---

## 4. Reproducing Milestone 1

```bash
# Step 2: Train all 4 AE runs and summarize
python src/train_ae.py --run-id ae_run1_default_lat128 --latent-dim 128 --epochs 50
python src/train_ae.py --run-id ae_run2_lat64 --latent-dim 64 --epochs 50
python src/train_ae.py --run-id ae_run3_lat256 --latent-dim 256 --epochs 50
python src/train_ae.py --run-id ae_run4_denoise_lat128 --latent-dim 128 --denoising --noise-std 0.15 --epochs 50
python src/summarize_ae.py

# Step 3: Latent space inspection
python src/analyze_latent.py

# Step 4: Classification (100% and 10% regimes) + single final TEST evaluation
python src/train_cls.py --run-id cls_100pct_linear_probe --model-type linear_probe --regime 100pct --epochs 30
python src/evaluate_cls.py

# Run automated verification tests
pytest -v tests/
```
