# Deep Learning – Transfer Learning vs. Training from Scratch

One script, one figure, PyTorch. Compares two models trained on the **same 2,000
CIFAR-10 images** for the **same 10 epochs**:

1. **From scratch**: a small 3-layer CNN, every weight starts random
2. **Transfer**: MobileNetV2 pre-trained on ImageNet. The backbone is **frozen**
   and only a new 10-class head (one `Linear` layer) is trained

The question is how much ImageNet knowledge is worth when you only have a few
thousand labelled images.

Fine-tuning the backbone (unfreezing its top layers at a low learning rate) was
left out on purpose. Freezing it and training only the head is the core idea.

## Run

```bash
cd transfer_learning
python TransferLearningCifar10.py
```

Needs `torch`, `torchvision`, `numpy` and `matplotlib`. The first run downloads
CIFAR-10 (~170 MB, into `data/`, git-ignored) and the MobileNetV2 weights (~14 MB).
Takes about 3.5 minutes on CPU. Writes `plots/transfer_vs_scratch.png`.

Split: 2,000 train / 500 validation (both from the CIFAR-10 training set) /
2,000 test (from the CIFAR-10 test set). The validation set is only used for the
curves. Nothing is selected on it, and the test set is evaluated once at the end.

## Results (as measured)

| Model | Trainable params | Train acc | Val acc | Test acc |
|---|---|---|---|---|
| From scratch | 56,970 | 0.4120 | 0.3880 | **0.3800** |
| Transfer (frozen MobileNetV2) | 12,810 (of 2,236,682) | 0.9355 | 0.7400 | **0.7745** |

![Transfer vs. scratch](plots/transfer_vs_scratch.png)

## What was learned

- **Transfer roughly doubled test accuracy: 0.380 → 0.775.** It also trains
  **fewer** parameters (12,810 vs. 56,970). Only the head learns. The 2.2M
  backbone weights already encode edges, textures and object parts from 1.2M
  ImageNet images, and 2,000 CIFAR images are nowhere near enough to learn those
  from zero.
- **The pre-trained model is good after one epoch.** Validation accuracy was 0.712
  after epoch 1 and peaked at 0.756. The scratch CNN was still climbing at epoch
  10 (0.388), so more epochs would help it, but it starts from far behind.
- **The head overfits; the scratch model doesn't (yet).** Transfer train accuracy
  kept rising to 0.936 while validation stayed flat around 0.74. The gap grew from
  0.05 after epoch 1 to 0.20 after epoch 10. The scratch CNN's train and validation curves stay close together, so it
  is underfitting. On small data the bottleneck moves: from scratch you lack
  features, with transfer you lack examples for the head.
- **Freezing needs two things in PyTorch.** `requires_grad = False` stops the
  weights from being updated, but BatchNorm layers in `train()` mode still
  overwrite their ImageNet running statistics with statistics from our small
  batches. The backbone is kept in `eval()` mode for that reason (the overridden
  `train()` method). Only the trainable parameters are passed to the optimizer.
- **Inputs must look like ImageNet inputs.** The images are normalized with the
  ImageNet mean/std and upsampled 32 → 96 px. MobileNetV2 downsamples by 32×, so
  a raw 32×32 image would end up as a single 1×1 feature map.
