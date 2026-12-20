# Experimental Predictions — Team 6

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
3. **Reconstruction Quality & Expected Class Overlap (Team 6):**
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
3. **Expected Hardest & Easiest Classes (Team 6):**
   - **Hardest / most confused:** Fine-grained dog breeds (`3: Yorkshire terrier` vs. `4: wire-haired fox terrier`) and natural-background classes that overlapped heavily in Step 3 (`0: black grouse` vs. `1: wallaby`).
   - **Easiest:** Visually distinct classes with strong shape/colour cues (`8: vending machine`, `2: grey whale`, `9: trifle`).
---

## Milestone 2 — Study 1: Three Classifiers from Scratch (Step 1)
**Author:** Ahmed Mohamed Ahmed Osman (ahmma587-jpg)

### Setup
- Three established architectures trained from scratch (random initialization, no pretrained weights) on 100% TRAIN (11,274 images, 64x64 RGB) with identical augmentation (`RandomHorizontalFlip`), identical step budget (`max_steps=4000`, `batch_size=128`), and early stopping on `VAL` macro-F1:
  1. **Residual Network (`SmallResNet`):** 4-stage 64x64 ResNet (channels 32/64/128/256, 2 BasicBlocks/stage, ~2.80M params).
  2. **Efficient Network (`SmallEfficientNet`):** Inverted-residual MBConv network with depthwise separable convolutions (~1.07M params).
  3. **Vision Transformer (`SmallViT`):** Patch size 8x8 (64 patches), embed_dim=192, 6 Transformer blocks, 6 heads (~2.28M params).

### Predictions
1. **Expected Winner (`SmallResNet`):**
   - `SmallResNet` is expected to achieve the highest `VAL` macro-F1 among the three architectures and clearly beat Milestone 1's plain 4-layer `Scratch CNN` (79.16% VAL macro-F1). Deeper convolutional layers with skip connections preserve gradient flow and provide strong spatial inductive bias (translation equivariance and local edge/texture hierarchy) well-suited to ~11.3k images.
2. **Runner-up (`SmallEfficientNet`):**
   - `SmallEfficientNet` will rank close behind `SmallResNet` with less than half the parameters (~1.07M vs. ~2.80M). Its depthwise separable MBConv blocks retain strong convolutional inductive bias while reducing overfitting risk, though slightly lower representational capacity in early layers may leave a small accuracy gap vs. full 3x3 convolutions.
3. **Expected Rank #3 (`SmallViT`):**
   - Trained strictly from scratch on only 11,274 images with basic horizontal-flip augmentation, `SmallViT` lacks built-in convolutional locality biases and relies on learning spatial relationships purely from data via self-attention. Therefore, it is expected to converge slower and score noticeably lower than both convolutional architectures on VAL.
---

## Milestone 2 — Study 2: Five Optimisers on SmallResNet (Step 2)
**Author:** Ahmed Mohamed Ahmed Osman (ahmma587-jpg)

### Setup
- Selected classifier from Step 1: `SmallResNet` (2,797,610 params, 89.71% VAL macro-F1).
- Five optimisers compared with 3 logarithmically spaced learning rates each (15 runs total), holding model, augmentation (`RandomHorizontalFlip`), batch size (128), cosine schedule with 200-step warmup, and step budget (`max_steps=4000`, early stopping on VAL) fixed. All other hyperparameters follow PyTorch library defaults:
  1. `SGD + Nesterov` (`momentum=0.9`, `nesterov=True`, `wd=0`): `lr in {0.01, 0.03, 0.1}` (higher range since SGD does not normalize gradients by running RMS).
  2. `RMSprop` (`alpha=0.99`, `eps=1e-8`, `wd=0`): `lr in {1e-4, 3e-4, 1e-3}` (lower range since un-damped RMS scaling can oscillate at large LRs).
  3. `Adam` (`betas=(0.9, 0.999)`, `eps=1e-8`, `wd=0`): `lr in {3e-4, 1e-3, 3e-3}`.
  4. `NAdam` (`betas=(0.9, 0.999)`, `eps=1e-8`, `wd=0`): `lr in {3e-4, 1e-3, 3e-3}`.
  5. `AdamW` (`betas=(0.9, 0.999)`, `eps=1e-8`, `wd=1e-2` decoupled): `lr in {3e-4, 1e-3, 3e-3}`.

### Predictions
1. **Best Final VAL Macro-F1:** `AdamW` (at `lr=1e-3`) or `SGD + Nesterov` (at `lr=0.03` or `0.1`) is expected to achieve the highest final VAL macro-F1. `AdamW`'s decoupled weight decay regularizes the 2.80M weights better than plain `Adam`/`NAdam` (`wd=0`), reducing overfitting on 11,274 images.
2. **Fastest Convergence (Steps to 90% of Best VAL Accuracy):** `NAdam` and `Adam` are expected to reach 90% of their peak VAL accuracy in the fewest training steps due to adaptive per-parameter step scaling and Nesterov lookahead, whereas `SGD + Nesterov` will converge more slowly in early steps.
3. **Learning-Rate Sensitivity:** `RMSprop` at `1e-3` and `Adam`/`NAdam` at `3e-3` are expected to show noticeable drops or instability compared to their middle learning rates, while the lowest learning rates will under-converge within the 4,000-step budget.
---

## Milestone 2 — Study 3: Image Generation from the Autoencoder Decoder (Step 3)
**Author:** Ahmed Mohamed Ahmed Osman (ahmma587-jpg)

### Setup
- Selected Milestone 1 autoencoder: `ae_run3_lat256` (`latent_dim=256`, VAL MSE = 0.009276), with **no new training**.
- All 11,274 `TRAIN` images are encoded once without augmentation. Because `latent_dim=256 > 128` (~879–1,170 samples per class), we fit **Ledoit-Wolf shrinkage Gaussians** (one global Gaussian on all `TRAIN` codes and 10 class-conditional Gaussians on per-class `TRAIN` codes) and sample via Cholesky factorization ($z = \mu + L\epsilon$).
- Evaluation: FID against `TRAIN` (5,000 generated images using `torchmetrics` / `torch-fidelity`), Classifier Agreement using the best Step 2 classifier (`SmallResNet` with `Adam lr=1e-3`, 87.40% TEST Acc), and nearest-neighbor Copy Check against `TRAIN`.

### Predictions
1. **$N(0, I)$ vs. Fitted Gaussian:** Standard normal $N(0, I)$ codes will fall far outside the learned latent manifold of the plain autoencoder and decode into noisy, unrecognizable colour smudges (high FID). Fitting a Ledoit-Wolf Gaussian to `TRAIN` codes will land inside the decoder's learned region and yield far more coherent global layouts and much lower FID, though images will remain visibly blurry due to MSE reconstruction training.
2. **Class-Conditional Generation & Classifier Agreement:** Per-class Gaussians will capture coarse background/colour signatures (e.g., blue ocean for `grey whale`, white snow for `snowmobile`, structured grids for `vending machine`), so those classes will achieve the highest classifier agreement, while fine-grained textured classes (`Yorkshire terrier`, `wire-haired fox terrier`, `wallaby`) will have lower agreement and modest overall agreement (~20%–45%).
3. **Copy Check:** Because random Gaussian draws rarely coincide with exact training codes in 256-D space, nearest `TRAIN` neighbors will share similar overall colour/layout rather than being pixel copies (nearest-neighbor pixel RMSE well above zero).
---

## Milestone 2 — Study 4: Autoencoder with Discriminator (Step 4)
**Author:** Ahmed Mohamed Ahmed Osman (ahmma587-jpg)

### Setup
- Adding a scratch-trained convolutional Discriminator (4 `Conv 4x4, stride=2 + LeakyReLU` layers -> `4x4x512` -> `Linear(8192->1)`, ~2.76M params, zero pretrained losses — no VGG/LPIPS) in alternating adversarial training with `ae_run3_lat256`:
  - Encoder + Decoder objective: $\mathcal{L}_{AE} = \text{MSE}(x, \hat{x}) + \lambda_{\text{adv}} \cdot \mathcal{L}_{\text{adv}}(D(\hat{x}))$.
  - Two runs documented: (1) an unstabilized run (`lr_d=1e-3`, no spectral norm, `lambda_adv=0.05`) to expose failure behavior (early discriminator dominance), and (2) a stabilized run (Spectral Normalization on D, one-sided label smoothing `real=0.9`, TTUR `lr_ae=2e-4`, `lr_d=1e-4`, `betas=(0.5, 0.999)`, `lambda_adv=0.005`, 40 epochs).
- After training, D is discarded, Ledoit-Wolf Gaussians are refitted on the new encoder's `TRAIN` codes, and both generators are compared on VAL rebuilds, 5,000-image FID, Classifier Agreement, and Copy Check.

### Predictions
1. **Failure Mode (Unstabilized Run):** Without Spectral Normalization and with a 10x larger discriminator learning rate (`1e-3`) and high `lambda_adv=0.05`, the Discriminator will rapidly achieve near-perfect separation (`D_loss -> 0`, `P(real) -> 1`, `P(fake) -> 0`), starving the decoder of useful gradients (Early Dominance) and degrading reconstruction MSE.
2. **Sharpness vs. Pixel MSE Trade-off (Stable Run):** In the stabilized run, `P(real)` and `P(fake)` will remain balanced near `0.5`. Reconstructed and generated images will show noticeably sharper textures and edges than Plain AE, lowering FID below Plain AE's `234.57` (class-conditional) and improving Classifier Agreement above `29.62%`, while per-pixel VAL MSE will rise slightly above `0.009276` (since pixel-MSE rewards blurry averaging whereas adversarial loss rewards crisp high-frequency detail).
---

## Milestone 2 — Study 5: Usefulness of Generated Images at 10% Labels (Step 5)
**Author:** Ahmed Mohamed Ahmed Osman (ahmma587-jpg)

### Setup
- Selected generator (lower FID in Table 2.3): **Plain Autoencoder (`ae_run3_lat256`)** (Class-Conditional FID = `234.57` vs. `240.02` for AE + Discriminator).
- Strict 10% label budget: per-class Ledoit-Wolf Gaussians are fitted **exclusively** on the encoded codes of the saved Milestone 1 10% labelled subset (`1,128` images, 88–117 per class).
- Best classifier & optimiser from Step 2 held fixed: `SmallResNet` + `Adam (lr=1e-3, wd=0.0)`, identical augmentation (`RandomHorizontalFlip`), identical step budget (`max_steps=4000`, early stopping on VAL).
- Two regimes × 3 seeds (`42, 123, 456`) = 6 runs:
  - **Ratio 0:** 1,128 real labelled images only.
  - **Ratio 1:** 1,128 real + 1,128 generated images (1 generated image per real labelled image per class = 2,256 total).

### Predictions
1. **Expected Outcome (Slight Degradation or Tie):** Adding Ratio 1 generated images from the Plain Autoencoder is expected to result in either a **slight degradation** or a **statistical tie** compared to Ratio 0 on VAL and TEST macro-F1.
2. **Reasoning:** Although the synthetic images double the nominal dataset size and may provide minor colour/background regularization, Step 3 showed that Plain AE samples are blurry (FID = 234.57) with only `29.62%` overall classifier agreement (and `0%` on `beach wagon` and `vending machine`). Furthermore, fitting 256-D Gaussians on only ~88–117 labelled samples per class increases estimation noise, introducing label-noisy/blurry examples that can dilute the crisp discriminative features `SmallResNet` learns from the real 10% images.
