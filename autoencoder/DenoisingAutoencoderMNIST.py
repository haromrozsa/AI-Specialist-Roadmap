"""
Denoising autoencoder on MNIST — and reconstruction error as an anomaly score (PyTorch).

One small dense autoencoder: 784 -> 128 -> 32 -> 128 -> 784.
  1. Denoising: the input is a NOISY image, the target is the CLEAN image.
     The 32-number bottleneck cannot store the noise, so the network must
     learn what a digit looks like instead of copying pixels.
  2. Anomaly detection: the model is trained on every digit EXCEPT one.
     It only learned to reconstruct the digits it saw, so the held-out digit
     should come back worse. High reconstruction error = "this looks unusual".
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

torch.manual_seed(42)

ANOMALY_DIGIT = 7     # never shown during training
NOISE_STD = 0.5       # Gaussian noise added to the inputs (pixels are in [0, 1])
EPOCHS = 10
BATCH_SIZE = 128
N_VAL = 5000          # normal images held back to choose the anomaly threshold


# --- 1. Data ------------------------------------------------------------------
def load(train):
    ds = torchvision.datasets.MNIST("data", train=train, download=True)
    x = ds.data.float().view(-1, 784) / 255.0   # (N, 784), pixels in [0, 1]
    return x, ds.targets


x_all, y_all = load(train=True)
x_test, y_test = load(train=False)

# Training set: normal digits only. The anomaly digit is removed completely.
normal = x_all[y_all != ANOMALY_DIGIT]
normal = normal[torch.randperm(len(normal))]
x_train, x_val = normal[N_VAL:], normal[:N_VAL]
print(f"Train (no digit {ANOMALY_DIGIT}): {len(x_train):,}  val: {len(x_val):,}  test: {len(x_test):,}")


def add_noise(x):
    return (x + NOISE_STD * torch.randn_like(x)).clamp(0, 1)


# --- 2. Model -----------------------------------------------------------------
model = nn.Sequential(
    # encoder
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 32), nn.ReLU(),          # bottleneck: each image becomes 32 numbers
    # decoder
    nn.Linear(32, 128), nn.ReLU(),
    nn.Linear(128, 784), nn.Sigmoid(),      # output pixels back in [0, 1]
)


@torch.no_grad()
def recon_error(x, noisy=False):
    """Mean squared error per image between the clean image and the reconstruction."""
    model.eval()
    inp = add_noise(x) if noisy else x
    return ((model(inp) - x) ** 2).mean(dim=1)


# --- 3. Train: noisy in, clean out --------------------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(x_train))
    for i in range(0, len(x_train), BATCH_SIZE):
        clean = x_train[perm[i:i + BATCH_SIZE]]
        loss = F.mse_loss(model(add_noise(clean)), clean)   # target is the CLEAN image
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"  epoch {epoch:2d}  val MSE (noisy input) {recon_error(x_val, noisy=True).mean():.4f}")

# --- 4. Denoising result --------------------------------------------------------
x_test_normal = x_test[y_test != ANOMALY_DIGIT]
noisy_mse = ((add_noise(x_test_normal) - x_test_normal) ** 2).mean().item()
denoised_mse = recon_error(x_test_normal, noisy=True).mean().item()
print(f"\n=== Denoising (test, normal digits) ===")
print(f"MSE noisy input vs clean:     {noisy_mse:.4f}")
print(f"MSE reconstruction vs clean:  {denoised_mse:.4f}")

# --- 5. Anomaly detection by reconstruction error ------------------------------
# Scoring uses the CLEAN image: the question is "can the model rebuild this?"
val_err = recon_error(x_val)
test_err = recon_error(x_test)
is_anomaly = (y_test == ANOMALY_DIGIT).numpy()

# Threshold = 95th percentile of errors on NORMAL validation images,
# i.e. we accept ~5% false alarms. Chosen without looking at any anomaly.
threshold = torch.quantile(val_err, 0.95).item()
flagged = (test_err > threshold).numpy()

print(f"\n=== Anomaly detection (digit {ANOMALY_DIGIT} held out) ===")
print(f"ROC-AUC of reconstruction error:   {roc_auc_score(is_anomaly, test_err.numpy()):.4f}")
print(f"Threshold (95th pct of val error): {threshold:.4f}")
print(f"Anomalies caught (recall):         {flagged[is_anomaly].mean():.4f}")
print(f"False alarm rate on normal digits: {flagged[~is_anomaly].mean():.4f}")

print("\nMean reconstruction error per test digit:")
for d in range(10):
    marker = "  <- never seen in training" if d == ANOMALY_DIGIT else ""
    print(f"  {d}: {test_err[y_test == d].mean():.4f}{marker}")

# --- 6. Plots -----------------------------------------------------------------
os.makedirs("plots", exist_ok=True)

# 6a. Noisy input / reconstruction / clean original
torch.manual_seed(0)
sample = x_test_normal[:8]
noisy = add_noise(sample)
with torch.no_grad():
    rebuilt = model(noisy)
fig, axes = plt.subplots(3, 8, figsize=(10, 4))
for col in range(8):
    for row, (imgs, title) in enumerate([(noisy, "Noisy input"), (rebuilt, "Reconstruction"), (sample, "Clean original")]):
        ax = axes[row, col]
        ax.imshow(imgs[col].view(28, 28).numpy(), cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(title, fontsize=9)
fig.suptitle(f"Denoising autoencoder (noise std {NOISE_STD})")
fig.tight_layout()
fig.savefig("plots/denoising.png", dpi=120)

# 6b. Reconstruction error histogram: normal vs held-out digit
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(0, test_err.max().item(), 60)
ax.hist(test_err.numpy()[~is_anomaly], bins=bins, alpha=0.6, density=True, label="Normal digits (seen in training)")
ax.hist(test_err.numpy()[is_anomaly], bins=bins, alpha=0.6, density=True, label=f"Digit {ANOMALY_DIGIT} (never seen)")
ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold {threshold:.4f} (95th pct of val)")
ax.set_xlabel("Reconstruction error (MSE per image)")
ax.set_ylabel("Density")
ax.set_title("Reconstruction error as an anomaly score")
ax.legend()
fig.tight_layout()
fig.savefig("plots/anomaly_scores.png", dpi=120)
print("\nSaved plots/denoising.png and plots/anomaly_scores.png")
