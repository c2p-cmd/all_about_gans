# Hand-tuned QuickDraw CVAE (no gradient descent)

This experiment starts from the shipped weights (`GANs/GANs/Weights/cvae_epoch_120.safetensors`, latent 32, 64 filters) and edits them by hand, with no training step. Each change is either a number picked by hand or a closed-form statistic of what the trained encoder already outputs: a mean, a covariance, a Cholesky factor or a k-means split. The evaluation doesn't use a trained network either.

![comparison](comparison.png)

## What was changed

1. **Sharpen ×2** (`edits.sharpen`): multiply `decoder.conv3.weight` and `decoder.conv3.bias` by 2. The output sigmoid gets steeper, so strokes come out crisp instead of grey and smudged. With k=2 the share of grey pixels matches real drawings exactly (0.13 vs 0.14). Moving the ink threshold made things worse at every value tried.
2. **Per-class mixture prior** (`edits.prior_layer`, an architecture change): the app samples `z ~ N(0, I)` for every class. Pooled over classes, the encoder's codes do look like N(0, I): every dimension has variance 0.96–1.03. Each class, though, occupies its own differently shaped region, with per-dimension variances from 0.4 to 3.6. So the noise lands in places the decoder rarely saw for that class. The new prior layer sits in front of the unchanged decoder and computes
   `z' = mean_k + chol_k @ z`. Here `k` is one of 16 Gaussians per class. Each Gaussian is fitted in closed form (mean, covariance plus mean posterior variance, Cholesky) to a k-means split of the encoder's codes for the 10k training drawings of that class.
3. Also tried: **truncation** (`z -> t*z`, folded into `decoder.fc`). Samples become more recognisable but less varied, and the Fréchet distance gets worse, so it isn't used.

## Results

There are 8,000 samples (1,000 per class), and they are compared against QuickDraw rows the CVAE never trained on. kNN is a 10-nearest-neighbour classifier on PCA-64 features of real drawings; it measures how often a sample is recognised as the class requested. FD is the per-class Fréchet distance in that PCA space, a gradient-free stand-in for FID. "nn-train" is the median pixel distance from each sample to its nearest training drawing, and checks that samples aren't copies.

| variant | kNN class acc ↑ | FD ↓ | grey px (real ≈ 0.137) | nn-train |
|---|---|---|---|---|
| real drawings (unseen) | 0.879 | 1.00 | 0.137 | 7.16 |
| **shipped weights** | 0.648 | 5.19 | 0.253 | 7.32 |
| sharpen ×2 (drop-in) | 0.645 | 5.02 | 0.140 | 7.98 |
| truncate 0.9 + sharpen ×2 (drop-in) | 0.689 | 5.47 | 0.147 | 7.83 |
| class Gaussian prior | 0.807 | 2.90 | 0.249 | 6.87 |
| class Gaussian prior + sharpen ×2 | 0.800 | 2.65 | 0.137 | 7.50 |
| 8-mixture prior + sharpen ×2 | 0.857 | 1.77 | 0.132 | 7.09 |
| **16-mixture prior + sharpen ×2** | **0.872** | **1.67** | 0.132 | 7.07 |

Overall: the best variant gets class fidelity close to that of real drawings (0.87 vs 0.88), and its distance to the real distribution falls from 5.2 to 1.7, against a floor of about 1.0. Its samples sit as far from the training set as genuinely new drawings do, so they aren't memorised copies.

The trade-off is likelihood. Sharpening makes the decoder over-confident, so held-out −ELBO rises from 178.3 to 204.1 nats (186.6 at ×1.5). This is a better sampler and a worse density model. The prior layer changes only where samples are drawn from; reconstructions don't change.

Hyper-parameters (k, d, t, M) were chosen on a separate set (rows 100k+, a different seed). The table above uses rows 110k–113k and seed 2026.

## Other gradient-free ideas tried (none adopted)

These were tuned on rows 100k+ with seed 123, then the prior sizes were re-checked on rows 110k+ with two seeds. All are measured against the 16-mixture prior + sharpen ×2 above. Scores use the pixel-PCA judge and the random-CNN judge from `../../handbuilt_cgan`.

| idea | result |
|---|---|
| Encoder→decoder refinement chain (1–4 steps, mean or sampled z) | Slightly more recognisable (random-CNN kNN 0.76 → 0.78), but FD worsens at every step (39 → 44–74) and strokes thin out. |
| Self-consistency filter (keep the 50% the model reconstructs best) | kNN up, but diversity drops (recall 0.77 → 0.71) and FD 39 → 66: it keeps prototypical drawings. |
| Hand-written stroke thinning (3×3 box filter removes solidly filled interiors) | Worse on every metric. Samples have barely more solid fill than real drawings (2.8% vs 2.4%). |
| More prior components (M = 32, 64) | Within seed noise of M = 16 on the final split (random-CNN FD 29.2–30.4 for all three). |
| Prior temperature 0.9 / 1.1 | Trades recognisability against diversity; FD is not better. |

Within the no-gradient-descent rule, this model has plateaued. The remaining gap to real drawings (random-CNN FD about 30 vs 8.6 real-vs-real) comes from the decoder itself, whose shapes are simplified and blobby, and changing that requires training.

## Files

- `cvae_handtuned.safetensors`: same keys and shapes as `cvae_epoch_120`, with sharpening applied, so it drops into the app as-is. It loads into `../cvae.py`'s `CVAE(latent_dim=32, max_filters=64)` with `strict=True`.
- `cvae_handtuned_prior16.safetensors`: the prior layer: `prior.mean [128, 32]`, `prior.chol [128, 32, 32]`, `prior.pi [8, 16]`. Component `c*16 + j` belongs to class `c`.
- `run.py`: rebuilds both files, the table (`results.json`) and the figure. Runs on CPU with NumPy, SciPy and safetensors in about 5 minutes: `QUICKDRAW_DIR=../quick_draw_data python run.py`.
- `npnet.py`: NumPy forward pass, matching the MLX model to within 1e-4. `edits.py`: the weight edits. `metrics.py`: the gradient-free judge.

## Using the prior layer in the app

Only `sample` changes:

```swift
// prior: mean [128,32], chol [128,32,32], pi [8,16] loaded from cvae_handtuned_prior16.safetensors
func sample(labels: MLXArray) -> MLXArray {          // labels: [n] Int32
    let n = labels.shape[0], M = 16
    let j = MLXRandom.categorical(log(pi[labels]))    // component within the class, [n]
    let k = labels * M + j
    let eps = MLXRandom.normal([n, latentDim, 1])
    let z = mean[k] + matmul(chol[k], eps).squeezed(axis: -1)
    return decoder(z, labels: labels)
}
```

Side note: in `GANs/GANs/MyModels/VAE_QuickDraw8.swift`, `Encoder.callAsFunction` passes `x` into every conv (`conv2(x)`, `conv3(x)`, `cond_conv(x)`) instead of chaining `h`. Sampling never calls the encoder, so the app works today. Any reconstruction feature would fail, because `conv2` expects 16 input channels and `x` has 1.
