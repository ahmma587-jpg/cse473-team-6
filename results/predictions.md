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
