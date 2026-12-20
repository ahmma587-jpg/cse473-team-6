# CSE473 — Team 6 (Milestone 1: Unsupervised Representations & Classification)

**Author:** Ahmed Mohamed (`ahmma587-jpg`)  
**Dataset:** 10-class ImageNet-64 subset (Team 6) — 13,027 images total (`64x64x3` RGB)  
**Hardware:** Google Colab NVIDIA Tesla T4 GPU

---

## 1. Repository Structure

```text
cse473-team-6/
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

---

## Milestone 2 Summary (Classifiers, Optimisers, Generative AE, Discriminator & 10% Usefulness)

All Milestone 2 experiments were pre-registered in `results/predictions.md`, logged under `results/runs/m2_*.json`, verified on `VAL` before single held-out `TEST` evaluations, and tagged as `m2-final`.

### Key Results
- **Step 1 — Three Classifiers from Scratch (100% TRAIN, `table_2_1_classifiers.csv`):**
  - `SmallResNet` (2.80M params, **selected**): VAL F1 = `89.71%`, TEST Acc = `86.60%`, TEST F1 = `86.77%` (+9.67% over M1 Scratch CNN).
  - `SmallEfficientNet / MBConv` (1.07M params): VAL F1 = `83.62%`, TEST Acc = `81.60%`, TEST F1 = `81.68%`.
  - `SmallViT` (2.28M params): VAL F1 = `74.56%`, TEST Acc = `67.80%`, TEST F1 = `68.33%`.
- **Step 2 — Five Optimisers & From-Scratch `AdamW` (`table_2_2_optimisers.csv`, `src/custom_adamw.py`):**
  - Best setting: **`Adam` (`lr=0.001`, `wd=0.0`)** on `SmallResNet` — 3-seed VAL Acc = `89.86% ± 0.48%`, VAL F1 = `89.68% ± 0.50%`, single held-out **TEST Acc = `87.40%`**, **TEST F1 = `87.44%`**.
  - From-scratch `CustomAdamW` verified against `torch.optim.AdamW` over 60 float64 steps (`max |Δw| < 1e-12`).
- **Steps 3 & 4 — Plain AE vs. AE + Discriminator (`table_2_3_generation.csv`):**
  - **Plain AE (`ae_run3_lat256`, selected for Step 5 by lower FID):** Class-Cond FID = `234.57`, Global FID = `241.10`, N(0,I) FID = `375.93`, Classifier Agreement = `29.62%`, VAL MSE = `0.009276`.
  - **AE + Discriminator (`m2_s4_aedisc_stable`):** Class-Cond FID = `240.02`, Global FID = `247.43`, Classifier Agreement = `34.84%` (+5.22%), VAL MSE = `0.013043` (+40.6% pixel-MSE vs. sharpness trade-off). Failed early-dominance run documented in `m2_s4_aedisc_fail_dom.json`.
- **Step 5 — Usefulness of Generated Images at 10% Labels (`table_2_4_usefulness.csv`, 3 seeds):**
  - **Ratio 0 (1,128 Real Only):** VAL F1 = `65.16% ± 0.98%`, TEST F1 = `61.92% ± 2.84%`.
  - **Ratio 1 (1,128 Real + 1,128 Plain AE Gen):** VAL F1 = `65.84% ± 0.92%`, TEST F1 = `62.40% ± 0.71%` (**Statistical tie** in mean, with 4× lower TEST seed variance).

### Milestone 2 Files
- **Models & Scripts:** `src/m2_models.py`, `src/train_m2_cls.py`, `src/summarize_m2_s1.py`, `src/custom_adamw.py`, `src/summarize_m2_s2.py`, `src/m2_generate_ae.py`, `src/train_m2_aedisc.py`, `src/eval_m2_s4.py`, `src/m2_step5_usefulness.py`, `src/finalize_m2_cpu.py`.
- **Tables:** `results/table_2_1_classifiers.csv`, `results/table_2_2_optimisers.csv`, `results/table_2_3_generation.csv`, `results/table_2_4_usefulness.csv`.
- **Figures:** `results/figures/m2_fig1a_cls_curves.png` through `results/figures/m2_fig8_usefulness.png`.
