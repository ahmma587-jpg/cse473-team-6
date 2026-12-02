# Experimental Predictions — Team T38

## Milestone 1 — Study 1: Convolutional Autoencoder (4 Runs)
**Author:** Ahmed Mohamed (ahmma587-jpg)

### Setup
- Architecture: 4-stage Convolutional Encoder (64x64 -> 32 -> 16 -> 8 -> 4, channels 32/64/128/256 with BatchNorm + ReLU) + Linear bottleneck + symmetric Transposed-Conv Decoder with Sigmoid output.
- Loss: Pixel-wise Mean Squared Error (MSE) on images scaled to [0, 1].
- Fixed across all 4 runs: 50 epochs, Adam (lr=1e-3), batch size 128, seed 42.

### Predictions
1. **Effect of Latent Size (64 vs. 128 vs. 256):**
   - Increasing the latent dimension from 64 to 128 and 256 will strictly decrease VAL reconstruction MSE because a wider bottleneck preserves finer spatial and colour details.
   - However, the improvement from 128 to 256 should show diminishing returns compared to 64 -> 128, while adding more parameters in the dense bottleneck layers.
2. **Effect of Denoising (Run 4, latent=128, Gaussian noise sigma=0.15):**
   - Adding noise to training inputs will slightly increase (or roughly match) clean VAL reconstruction MSE compared to standard Run 1 (latent=128) because the network uses part of its capacity to filter noise rather than memorizing exact pixels.
   - However, denoising is expected to learn more robust, semantically meaningful features that may generalize better when the encoder is evaluated in Step 4 classification.
3. **Reconstruction Quality & Expected Class Overlap (Team T38):**
   - Because MSE averages pixel intensities, reconstructions will look slightly blurry, especially on high-frequency textures like `fur coat` (6), `Yorkshire terrier` (3), and `wire-haired fox terrier` (4).
   - Visually similar dog breeds (`3: Yorkshire terrier` and `4: wire-haired fox terrier`) and textured classes (`6: fur coat`) are expected to overlap most in the latent space.
---

## Milestone 1 — Study 2: Classification Comparison (Step 4)
**Author:** Ahmed Mohamed (ahmma587-jpg)

### Setup
- Chosen Autoencoder Encoder: `ae_run3_lat256` (latent_dim=256, best VAL MSE = 0.009276).
- Models compared (5):
  1. **Linear Probe:** Frozen AE encoder + single linear layer (256 -> 10).
  2. **MLP Probe:** Frozen AE encoder + 2-layer MLP head (256 -> 128 -> 10 with ReLU + Dropout).
  3. **Fine-tuned AE Encoder:** Unfrozen AE encoder initialized from `ae_run3_lat256` + linear head.
  4. **Supervised CNN (Scratch):** Identical `ConvEncoder` architecture trained from random initialization.
  5. **Pretrained ResNet-18:** ImageNet-pretrained ResNet-18 adapted to 10 classes.
- Label Regimes: **100% TRAIN** vs. **10% TRAIN** (stratified split). All tuning/selection on `VAL`; `TEST` evaluated once at the end.

### Predictions
1. **Expected Ranking at 100% Labels:**
   - **Pretrained ResNet-18** will achieve the highest accuracy by a clear margin due to deep hierarchical features pretrained on full ImageNet.
   - **Fine-tuned AE Encoder** and **Supervised CNN (Scratch)** will outperform both frozen probes significantly, with similar performance to each other at 100% data.
   - **MLP Probe** will outperform **Linear Probe** because Step 3 showed the 256-D AE latent space is entangled and background-driven (5-NN same-class rate = 22.04%), so a non-linear head can disentangle class boundaries better than a single linear layer.
2. **Expected Effect of Reducing Labels to 10%:**
   - All models will drop in accuracy, with **Supervised CNN (Scratch)** suffering the largest relative drop due to overfitting on ~1,126 training images.
   - **Fine-tuned AE Encoder** is expected to beat **Supervised CNN (Scratch)** more clearly at 10% labels because unsupervised pretraining provides useful low-level edge/colour filters.
   - **Pretrained ResNet-18** should remain the most resilient in the 10% regime.
3. **Expected Hardest & Easiest Classes (Team T38):**
   - **Hardest / most confused:** Fine-grained dog breeds (`3: Yorkshire terrier` vs. `4: wire-haired fox terrier`) and natural-background classes that overlapped heavily in Step 3 (`0: black grouse` vs. `1: wallaby`).
   - **Easiest:** Visually distinct classes with strong shape/colour cues (`8: vending machine`, `2: grey whale`, `9: trifle`).
