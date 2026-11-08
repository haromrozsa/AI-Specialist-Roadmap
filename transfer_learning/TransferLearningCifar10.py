"""
Transfer learning vs. training from scratch — on a small dataset (PyTorch).

Same 2,000 CIFAR-10 training images, same 10 epochs, two models:
  1. A small CNN trained from scratch (every weight starts random)
  2. MobileNetV2 pre-trained on ImageNet, backbone FROZEN, only a new
     classification head is trained

The question: how much does knowledge learned on ImageNet help when you
only have a few thousand labelled images?
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

torch.manual_seed(42)
rng = np.random.default_rng(42)

N_TRAIN, N_VAL, N_TEST = 2000, 500, 2000
EPOCHS = 10
BATCH_SIZE = 64
IMG_SIZE = 96   # MobileNetV2 was trained on 224x224; 32x32 is too small for its 32x downsampling

# ImageNet statistics: the pre-trained backbone expects inputs normalized exactly like this
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --- 1. Small random subset of CIFAR-10 --------------------------------------
def to_tensors(ds, idx):
    x = torch.tensor(ds.data[idx]).permute(0, 3, 1, 2).float() / 255.0  # (N, 3, 32, 32)
    x = (x - MEAN) / STD
    y = torch.tensor(ds.targets)[idx]
    return x, y


train_ds = torchvision.datasets.CIFAR10("data", train=True, download=True)
test_ds = torchvision.datasets.CIFAR10("data", train=False, download=True)
idx = rng.choice(len(train_ds), N_TRAIN + N_VAL, replace=False)
x_train, y_train = to_tensors(train_ds, idx[:N_TRAIN])
x_val, y_val = to_tensors(train_ds, idx[N_TRAIN:])
x_test, y_test = to_tensors(test_ds, rng.choice(len(test_ds), N_TEST, replace=False))
print(f"Train: {tuple(x_train.shape)}, val: {tuple(x_val.shape)}, test: {tuple(x_test.shape)}")


# --- 2. Model A: small CNN from scratch --------------------------------------
def build_scratch_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(64, 10),
    )


# --- 3. Model B: frozen pre-trained backbone + new head ----------------------
class TransferModel(nn.Module):
    def __init__(self):
        super().__init__()
        mobilenet = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V1")
        self.backbone = mobilenet.features          # the convolutional feature extractor
        for p in self.backbone.parameters():
            p.requires_grad = False                 # freeze: ImageNet features are reused as-is
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10))  # the only new weights

    def train(self, mode=True):
        super().train(mode)
        # requires_grad=False does NOT freeze BatchNorm: in train mode it still
        # overwrites its ImageNet running statistics with ones from our batches.
        # Keeping the backbone in eval mode is the second half of "frozen".
        self.backbone.eval()
        return self

    def forward(self, x):
        x = F.interpolate(x, size=IMG_SIZE, mode="bilinear", align_corners=False)
        x = self.backbone(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    preds = torch.cat([model(xb).argmax(1) for xb in x.split(256)])
    return (preds == y).float().mean().item()


def train(model):
    # only the trainable parameters go to the optimizer
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    history = {"train": [], "val": []}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(N_TRAIN)
        for i in range(0, N_TRAIN, BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            loss = F.cross_entropy(model(x_train[b]), y_train[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history["train"].append(accuracy(model, x_train, y_train))
        history["val"].append(accuracy(model, x_val, y_val))
        print(f"  epoch {epoch:2d}  train acc {history['train'][-1]:.4f}  val acc {history['val'][-1]:.4f}")
    return history


results = {}
for name, build in [("From scratch", build_scratch_cnn), ("Transfer (frozen MobileNetV2)", TransferModel)]:
    model = build()
    trainable, total = count_params(model)
    print(f"\n=== {name} ===  trainable params: {trainable:,} / total: {total:,}")
    history = train(model)
    test_acc = accuracy(model, x_test, y_test)   # test set touched once, after training
    print(f"{name}: test accuracy = {test_acc:.4f}")
    results[name] = (history, test_acc, trainable)

# --- 4. Summary ---------------------------------------------------------------
print(f"\n=== Summary ({N_TRAIN:,} training images, {EPOCHS} epochs) ===")
print(f"{'Model':<32}{'trainable params':>18}{'train acc':>11}{'val acc':>9}{'test acc':>10}")
for name, (hist, test_acc, trainable) in results.items():
    print(f"{name:<32}{trainable:>18,}{hist['train'][-1]:>11.4f}{hist['val'][-1]:>9.4f}{test_acc:>10.4f}")

# --- 5. Plot: accuracy per epoch ----------------------------------------------
os.makedirs("plots", exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))
epochs = range(1, EPOCHS + 1)
for (name, (hist, test_acc, _)), color in zip(results.items(), ["tab:gray", "tab:blue"]):
    ax.plot(epochs, hist["train"], "--", color=color, label=f"{name}: train")
    ax.plot(epochs, hist["val"], "-o", color=color, label=f"{name}: val (test {test_acc:.3f})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.set_title(f"CIFAR-10, {N_TRAIN:,} training images: transfer learning vs. from scratch")
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("plots/transfer_vs_scratch.png", dpi=120)
print("\nSaved plots/transfer_vs_scratch.png")
