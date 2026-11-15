# Deep Learning – Denoising Autoencoder & Anomaly Detection

One PyTorch script, two figures. A small dense autoencoder on MNIST:

```
784 -> 128 -> 32 -> 128 -> 784
       encoder  ^  decoder
           bottleneck (each image becomes 32 numbers)
```

1. **Denoising**: the input is the image plus Gaussian noise (std 0.5), the target is
   the **clean** image. The 32-number bottleneck has no room to store the noise, so
   the network has to learn what digits look like rather than copy pixels.
2. **Anomaly detection**: the model is trained on every digit **except 7**. The idea
   is that it can only rebuild what it has seen, so a 7 should come back with a
   higher reconstruction error. The threshold is the 95th percentile of the error on
   normal validation images (about 5% false alarms) and is chosen without looking at
   any 7s.

Convolutional layers, a variational autoencoder and threshold tuning were left out
on purpose. The point is the bottleneck and the reconstruction error.

## Run

```bash
cd autoencoder
python DenoisingAutoencoderMNIST.py
```

Needs `torch`, `torchvision`, `numpy`, `matplotlib` and `scikit-learn`. The first run
downloads MNIST (~11 MB, into `data/`, git-ignored). Takes about 1.5 minutes on CPU.
Writes `plots/denoising.png` and `plots/anomaly_scores.png`.

Split: 48,735 train / 5,000 validation (both from the MNIST training set, 7s removed)
/ 10,000 test (MNIST test set, all digits, 1,028 of them 7s).

## Results (as measured)

**Denoising** (test set, normal digits):

| | MSE vs. clean image |
|---|---|
| Noisy input | 0.1154 |
| Autoencoder reconstruction | **0.0221** |

![Denoising](plots/denoising.png)

**Anomaly detection** (digit 7 held out):

| Metric | Value |
|---|---|
| ROC-AUC of reconstruction error | **0.6091** |
| Threshold (95th pct of validation error) | 0.0438 |
| 7s caught (recall) | **0.0798** |
| False alarm rate on normal digits | 0.0458 |

Mean reconstruction error per test digit:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0252 | 0.0136 | 0.0336 | 0.0289 | 0.0251 | 0.0304 | 0.0258 | **0.0295** | 0.0310 | 0.0205 |

![Anomaly scores](plots/anomaly_scores.png)

## What was learned

- **Denoising works: error drops about 5×, from 0.1154 to 0.0221.** The
  reconstructions are clean but blurry. MSE loss is minimised by the *average*
  of all plausible digits, and an average of slightly different strokes is a blur.
- **Anomaly detection, as set up here, barely works.** AUC 0.61 is only a little
  better than chance (0.5). At a 5% false-alarm rate, only **8.0%** of the 7s are
  caught, compared with 4.6% of normal digits. The two histograms almost
  completely overlap.
- **The model never saw a 7, yet rebuilds it better than digits it did see.** The
  mean error for 7 (0.0295) is lower than for 2 (0.0336), 8 (0.0310) and 5 (0.0304).
  The autoencoder did not learn "the digits 0–6, 8, 9". It learned "white strokes on
  black", which is general enough to draw a 7 out of parts of 1s and 9s.
- **Reconstruction error mostly measures how much ink there is, not whether the
  image is new.** The 1 has by far the lowest error (0.0136) because it is a single
  thin stroke with few pixels to get wrong. A score that depends on how complex the
  image is gets mixed up with "unusual". A held-out digit is a near-neighbour of the
  training data, which makes it a hard test. The method works better when anomalies
  look clearly different, such as a scratch or a blank or broken sensor reading.
- **The threshold behaved as designed.** It was picked only from normal validation
  images to allow 5% false alarms, and the measured test false-alarm rate was 4.6%.
  The threshold was fine. What failed is that the score barely separates the 7s.
- **The bottleneck is an embedding.** The encoder half alone turns each image into
  32 numbers that the decoder can rebuild it from. Embeddings in RAG and NLP use
  the same idea: a compact vector that keeps what matters about the input.
