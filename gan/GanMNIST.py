"""
GAN basics on MNIST (PyTorch).

Two small dense networks play a game:
  - Generator G:     random noise z (64 numbers) -> fake 28x28 image
  - Discriminator D: image -> probability that it is REAL

D is trained to tell real from fake. G is trained to fool D.
Neither ever sees a "correct" fake image - G only learns through D's gradient.

A fixed batch of noise vectors is pushed through G after selected epochs,
so the plot shows the SAME 8 samples improving over training.
"""

import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

torch.manual_seed(42)

Z_DIM = 64
EPOCHS = 20
BATCH_SIZE = 128
SNAPSHOT_EPOCHS = [1, 2, 5, 10, 20]   # rows in the plot

# --- 1. Data: pixels scaled to [-1, 1] to match the generator's Tanh output ---
ds = torchvision.datasets.MNIST("data", train=True, download=True)
x_real_all = ds.data.float().view(-1, 784) / 127.5 - 1.0
print(f"Training images: {len(x_real_all):,}")

# --- 2. Models ------------------------------------------------------------------
G = nn.Sequential(
    nn.Linear(Z_DIM, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 512), nn.LeakyReLU(0.2),
    nn.Linear(512, 784), nn.Tanh(),           # fake image, pixels in [-1, 1]
)
D = nn.Sequential(
    nn.Linear(784, 512), nn.LeakyReLU(0.2),
    nn.Linear(512, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 1),                        # a logit: > 0 means "real"
)

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
bce = F.binary_cross_entropy_with_logits

fixed_z = torch.randn(8, Z_DIM)   # same noise every snapshot
snapshots = {}

# --- 3. Training loop -------------------------------------------------------------
print("\nepoch  loss_D  loss_G  D(real)  D(fake)")
for epoch in range(1, EPOCHS + 1):
    perm = torch.randperm(len(x_real_all))
    sums = torch.zeros(4)
    n_batches = 0
    for i in range(0, len(x_real_all), BATCH_SIZE):
        real = x_real_all[perm[i:i + BATCH_SIZE]]
        n = len(real)
        ones, zeros = torch.ones(n, 1), torch.zeros(n, 1)

        # (a) Discriminator step: real -> 1, fake -> 0.
        #     detach() so this step does not update G.
        fake = G(torch.randn(n, Z_DIM))
        d_real, d_fake = D(real), D(fake.detach())
        loss_D = bce(d_real, ones) + bce(d_fake, zeros)
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # (b) Generator step: make D say "real" (1) for the fakes.
        #     This is the "non-saturating" loss: -log D(G(z)) instead of log(1 - D(G(z))),
        #     which gives G strong gradients early on, when D easily spots its fakes.
        loss_G = bce(D(fake), ones)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        sums += torch.tensor([loss_D.item(), loss_G.item(),
                              torch.sigmoid(d_real).mean().item(),
                              torch.sigmoid(d_fake).mean().item()])
        n_batches += 1

    l_d, l_g, p_real, p_fake = (sums / n_batches).tolist()
    print(f"{epoch:5d}  {l_d:6.3f}  {l_g:6.3f}  {p_real:7.3f}  {p_fake:7.3f}")

    if epoch in SNAPSHOT_EPOCHS:
        with torch.no_grad():
            snapshots[epoch] = G(fixed_z).view(-1, 28, 28).numpy()

# --- 4. Plot: rows = epochs, columns = the same 8 noise vectors ------------------
os.makedirs("plots", exist_ok=True)
fig, axes = plt.subplots(len(SNAPSHOT_EPOCHS), 8, figsize=(9, 1.2 * len(SNAPSHOT_EPOCHS) + 0.6))
for row, epoch in enumerate(SNAPSHOT_EPOCHS):
    for col in range(8):
        ax = axes[row, col]
        ax.imshow(snapshots[epoch][col], cmap="gray", vmin=-1, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(f"epoch {epoch}", fontsize=9)
fig.suptitle("GAN samples from the same 8 noise vectors over training")
fig.tight_layout()
fig.savefig("plots/samples_over_epochs.png", dpi=120)
print("\nSaved plots/samples_over_epochs.png")
