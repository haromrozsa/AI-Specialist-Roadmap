# Deep Learning – GAN Basics (MNIST)

One PyTorch script, one figure. Two small dense networks trained against each other:

```
noise z (64) --> Generator G --> fake image (784) --+
                                                    +--> Discriminator D --> real or fake?
                       real MNIST image (784) ------+
```

- **D** is trained to output "real" for MNIST images and "fake" for G's images.
- **G** is trained to make D say "real" for its fakes. G never sees a real image.
  It learns only through the gradient that flows back through D.

Each batch does one D step (with `fake.detach()`, so G is not updated) and then one G
step. G uses the *non-saturating* loss `-log D(G(z))` rather than `log(1 - D(G(z)))`,
because the latter gives almost no gradient early on, when D easily spots the fakes.

A fixed batch of 8 noise vectors is passed through G after epochs 1, 2, 5, 10 and 20,
so the figure shows the **same** 8 samples changing over training.

Left out on purpose: convolutional layers (DCGAN), FID or any other quality metric,
and stability tricks (label smoothing, spectral norm, WGAN loss).

## Run

```bash
cd gan
python GanMNIST.py
```

Needs `torch`, `torchvision` and `matplotlib`. The first run downloads MNIST (~11 MB,
into `data/`, git-ignored). Takes about 7 minutes on CPU (20 epochs over 60,000
images). Writes `plots/samples_over_epochs.png`.

## Results (as measured)

Per-epoch averages. `D(real)` and `D(fake)` are D's mean "real" probability on real
and generated images. At the theoretical equilibrium both would be 0.5.

| Epoch | loss_D | loss_G | D(real) | D(fake) |
|---|---|---|---|---|
| 1 | 0.896 | 1.432 | 0.772 | 0.430 |
| 2 | 0.725 | 2.094 | 0.773 | 0.287 |
| 5 | 0.609 | 2.618 | 0.807 | 0.205 |
| 9 | 0.528 | 3.025 | 0.838 | 0.167 |
| 10 | 0.543 | 2.722 | 0.829 | 0.175 |
| 15 | 0.787 | 1.974 | 0.751 | 0.258 |
| 20 | 0.956 | 1.494 | 0.685 | 0.321 |

![Samples over epochs](plots/samples_over_epochs.png)

## What was learned

- **G learns to draw digits without ever seeing one.** Epoch 1 gives grey blobs,
  epoch 5 gives stroke-like shapes, and by epoch 20 most samples are readable
  (8, 9, 4, 6). The only signal G gets is D's opinion.
- **The losses do not say whether the images are getting better.** In a normal model
  falling loss means progress. Here `loss_G` *rose* from 1.43 to 3.03 over the first
  9 epochs, while the samples clearly improved. The loss measures G against the
  current D, and D was improving at the same time. It is a two-player game with a
  moving target, which is why GAN papers use separate quality metrics such as FID.
- **D led for the first half, then G caught up.** Up to epoch 9, D got better at
  catching fakes (`D(fake)` 0.43 → 0.17). After that the trend reversed: by epoch 20,
  `D(fake)` was back up to 0.32 and `D(real)` down to 0.69. The two are moving
  towards 0.5, but are not there after 20 epochs.
- **The same noise vector does not keep the same digit.** Some columns change digit
  between snapshots, because G's mapping from noise to image keeps shifting while it
  chases D. That is one visible sign of how unstable GAN training is.
- **Dense layers leave salt noise.** The scattered white pixels in the background are
  still there at epoch 20. A dense G treats every pixel independently. Convolutional
  layers (DCGAN) share weights across nearby pixels and produce smoother images. This
  was left out to keep the demo small.
