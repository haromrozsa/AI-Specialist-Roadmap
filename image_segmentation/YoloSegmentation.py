"""
Instance segmentation with a pretrained YOLOv8-seg model.

Detection answers "where is the object?" with a rectangle.
Segmentation answers "which pixels belong to the object?" with a mask.

This script runs a pretrained YOLOv8n-seg model (COCO, 80 classes) on the two
sample images that ship with the ultralytics package, draws the masks by hand,
and measures how much of each bounding box the object actually fills.

No training: inference and mask visualization carry the concept.
"""
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ASSETS

IMAGES = ["bus.jpg", "zidane.jpg"]
CONFIDENCE = 0.25
PLOT_DIR = "plots"

# Fixed colours so the plot is the same on every run.
COLOURS = plt.cm.tab10(np.arange(10))[:, :3]

model = YOLO("yolov8n-seg.pt")  # downloaded on first run (~7 MB)
os.makedirs(PLOT_DIR, exist_ok=True)

fig, axes = plt.subplots(len(IMAGES), 2, figsize=(12, 6 * len(IMAGES)))

for row, name in enumerate(IMAGES):
    image_bgr = cv2.imread(str(ASSETS / name))
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    # retina_masks=True returns masks at the original image size,
    # so mask pixel (y, x) lines up with image pixel (y, x).
    result = model(image_bgr, conf=CONFIDENCE, retina_masks=True, verbose=False)[0]

    boxes = result.boxes.xyxy.cpu().numpy()             # (N, 4) x1, y1, x2, y2
    classes = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy() > 0.5       # (N, H, W) boolean

    print(f"\n{name}: {width}x{height}, {len(boxes)} objects, mask array shape {masks.shape}")
    print(f"{'#':>2}  {'class':<10} {'conf':>5}  {'box px':>8}  {'mask px':>8}  {'mask/box':>8}")

    overlay = image.astype(float) / 255
    box_ax, mask_ax = axes[row]
    box_ax.imshow(image)

    for i, (box, cls, score, mask) in enumerate(zip(boxes, classes, scores, masks)):
        colour = COLOURS[i % len(COLOURS)]
        label = result.names[cls]

        x1, y1, x2, y2 = box
        box_area = (x2 - x1) * (y2 - y1)
        mask_area = mask.sum()
        print(f"{i:>2}  {label:<10} {score:>5.2f}  {box_area:>8.0f}  {mask_area:>8d}  {mask_area / box_area:>8.2f}")

        # Left: what a detector gives you.
        box_ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor=colour, linewidth=2))
        box_ax.text(x1, y1, f"{label} {score:.2f}", color="white", fontsize=8,
                    bbox=dict(facecolor=colour, edgecolor="none", pad=1))

        # Right: blend the colour into only the pixels where the mask is True.
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * colour

    # Boxes of neighbouring objects overlap a lot; their masks should not.
    # Compare the two IoUs for the pair of objects whose boxes overlap most.
    def box_iou(a, b):
        w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = w * h
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

    pairs = [(i, j) for i in range(len(boxes)) for j in range(i + 1, len(boxes))]
    i, j = max(pairs, key=lambda p: box_iou(boxes[p[0]], boxes[p[1]]))
    mask_iou = (masks[i] & masks[j]).sum() / (masks[i] | masks[j]).sum()
    print(f"Most-overlapping pair #{i} {result.names[classes[i]]} / #{j} {result.names[classes[j]]}: "
          f"box IoU {box_iou(boxes[i], boxes[j]):.2f}, mask IoU {mask_iou:.2f}")

    mask_ax.imshow(overlay)
    box_ax.set_title(f"{name}: detection (boxes)")
    mask_ax.set_title(f"{name}: segmentation (masks)")
    box_ax.axis("off")
    mask_ax.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "segmentation.png"), dpi=100)
print(f"\nSaved {PLOT_DIR}/segmentation.png")
