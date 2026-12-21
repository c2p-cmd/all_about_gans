# A gradient-free "CGAN" for QuickDraw

This follows up the hand-tuned CVAE (`../vae/hand_tuned`) by asking whether a different, GAN-style architecture can beat it when nothing is trained with gradient descent. A real CGAN can't be built that way, because adversarial training *is* gradient descent. This experiment keeps the two GAN ingredients and builds each by hand:

- **Generator, a different architecture:** a per-class mixture of probabilistic PCA in pixel space (`gan_parts.MPPCA`). Each of the 16 components per class is a one-layer linear generator `x = sharpen(mean_k + W_k z)`. Its weights come in closed form from k-means plus an eigendecomposition of the training drawings (Tipping & Bishop's maximum-likelihood solution). The output sharpening (k=12) was picked by hand.
- **Discriminator, hand-written:** fixed 3×3 Sobel and diagonal edge filters plus a Laplacian, split by polarity and average-pooled to a 7×7 grid. A closed-form quadratic discriminant (one Gaussian for real, one for fake, per class) then gives `log D/(1-D)`.
- **The adversarial step, without gradients:**
  - (a) Reweight the generator's mixture components by the discriminator's average score, which is a weight edit.
  - (b) Rejection or top-fraction filtering of samples, as in Discriminator Rejection Sampling (Azadi et al., 2019).

## Two judges, because one gets fooled

The first judge, from the CVAE experiment, works in pixel-PCA space. The linear generator lives in that same space, so this judge flatters it: it scores higher than *real* drawings on kNN. So there is a second judge built from a CNN with **random, untrained** weights. It shares no features with either the pixel-PCA judge or the discriminator. Precision and recall (Kynkäänniemi et al., 2019) are also reported, to catch mode dropping.

## Results

The scores below are on untouched rows (110k–116k, seed 2026, 1,000 samples per class). Settings were tuned on rows 100k+ with seed 123.

| | kNN pix ↑ | FD pix ↓ | kNN rand-CNN ↑ | FD rand-CNN ↓ | recall rand-CNN ↑ |
|---|---|---|---|---|---|
| real drawings (unseen) | 0.885 | 1.01 | 0.787 | 8.6 | 0.915 |
| **hand-tuned CVAE** (16-mix prior + sharpen) | 0.864 | **1.72** | 0.758 | **31.5** | **0.734** |
| linear generator (MPPCA) | 0.890 | 1.85 | 0.740 | 55.9 | 0.635 |
| MPPCA + hand-built D filter (top 50%) | 0.895 | 2.22 | 0.780 | 38.7 | 0.639 |
| hand-tuned CVAE + D filter (top 50%) | 0.849 | 2.97 | 0.732 | 44.3 | 0.727 |

![comparison](comparison.png)

## What I learned

1. **The CVAE stays best.** The linear generator looks competitive only to the pixel-PCA judge. On the independent random-CNN judge it is clearly worse (FD 56 vs 32) and less diverse. By eye, its samples are detailed but ghosted, with several strokes overlaid.
2. **The hand-written discriminator doesn't help.** Even at its best setting it tells real from fake on held-out data only 61–71% of the time (chance is 50%). Hand-picked edge features can't see what is wrong with the fakes.
   - Reweighting the components by the raw density ratio collapsed class fidelity (kNN fell to 0.36), because a few extreme ratios dominate.
   - A robust version (geometric mean, small step) was neutral.
   - Filtering hurt the CVAE on every metric.
3. **Watch out for metrics that look like wins.** Filtering the linear generator with the discriminator improved its random-CNN FD (56 → 39) and kNN. The images it kept, though, are *worse*: dense, scribbly, over-inked, with swords turned into horizontal smudges (right-hand panel). The discriminator rewards edge energy, and random CNN features partly agree with it. Without a look at the pictures this would have read as an improvement.

Overall: without gradient descent, the main gains come from fitting the sampling distribution to what the trained network already knows, as in the CVAE prior layer. A discriminator only pays off when it can learn features, which brings back the training this experiment rules out. If the rule is lifted, the obvious next step is a learned discriminator, such as the U-Net GAN discriminator, used to fine-tune the CVAE decoder.

## Files

- `gan_parts.py`: MPPCA generator, hand-written discriminator, gradient-free adversarial steps, random-CNN judge, precision/recall.
- `run.py`: final comparison. Writes `results.json` and `comparison.png` and reuses `../vae/hand_tuned` (NumPy forward pass, metrics, CVAE weights). Run it with `QUICKDRAW_DIR=../vae/quick_draw_data python run.py`; it takes about 8 minutes on 4 CPU cores.
