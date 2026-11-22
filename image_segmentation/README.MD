# Computer Vision – Instance Segmentation (YOLOv8-seg)

One script, one figure. A pretrained YOLOv8n-seg model (COCO, 80 classes) runs on
the two sample photos that ship inside the `ultralytics` package (`bus.jpg`,
`zidane.jpg`), so there are no input files to manage.

- **Detection** (`yolo_basics/`) answers *where is the object?* with a rectangle.
- **Segmentation** answers *which pixels are the object?* with a mask: one
  `True`/`False` value per pixel, per object.

The masks are drawn by hand with numpy (`overlay[mask] = blend`) instead of
`results.plot()`, so it is clear that a mask is just a boolean array the size of
the image.

No training and no U-Net, on purpose. Inference and mask visualization are enough
to show the concept.

## Run

```bash
cd image_segmentation
pip install ultralytics
python YoloSegmentation.py
```

The first run downloads `yolov8n-seg.pt` (~7 MB, git-ignored). It takes about 20
seconds on CPU and writes `plots/segmentation.png`.

Verified with ultralytics 8.3.40 and PyTorch 2.3.1 on Python 3.8.

## Results (as measured)

| Image | # | Class | Conf | Box px | Mask px | Mask / box |
|---|---|---|---|---|---|---|
| bus.jpg | 0 | person | 0.88 | 68,033 | 21,979 | 0.32 |
| | 1 | person | 0.86 | 98,538 | 51,523 | 0.52 |
| | 2 | person | 0.84 | 55,241 | 34,497 | 0.62 |
| | 3 | bus | 0.84 | 394,076 | 259,770 | 0.66 |
| | 4 | person | 0.41 | 25,182 | 12,330 | 0.49 |
| | 5 | skateboard | 0.39 | 8,361 | 2,574 | 0.31 |
| zidane.jpg | 0 | person | 0.86 | 501,823 | 227,513 | 0.45 |
| | 1 | person | 0.85 | 274,864 | 154,720 | 0.56 |
| | 2 | tie | 0.65 | 24,550 | 10,488 | 0.43 |

For the pair of objects whose boxes overlap most in each image:

| Image | Pair | Box IoU | Mask IoU |
|---|---|---|---|
| bus.jpg | person #1 / bus | 0.15 | **0.00** |
| zidane.jpg | person #0 / person #1 | 0.33 | **0.01** |

![Detection vs. segmentation](plots/segmentation.png)

## What was learned

- **A box is roughly half background.** Across all 9 objects the mask fills on
  average **48%** of its box (from 0.31 to 0.66). A walking person with legs apart
  fills only 32%. The bus, a blocky shape, fills 66%. Any measurement taken
  "inside the box", such as area, colour or a crop for a second model, is about
  half made of other things.
- **Boxes overlap where objects do not.** The two men in `zidane.jpg` have boxes
  with IoU 0.33, but their masks overlap at only 0.01. The person in front of the
  bus is fully inside the bus box, yet the bus mask leaves him out (mask IoU 0.00).
  Separating touching or overlapping objects is what masks are for.
- **The same model gives both.** YOLOv8-seg is the detector plus a mask head. Each
  detection comes with a box, a class, a confidence *and* a mask, so moving from
  detection to segmentation is a different weights file, not a different pipeline.
- **Mistakes in the detector carry over to the masks.** The 0.39 "skateboard" is a
  false positive on the walking person's shoe. It gets a mask anyway. The mask is
  only as good as the detection it belongs to, and the confidence threshold (0.25)
  decides what gets one.
- **Mask edges are coarse.** The model predicts masks at a lower resolution and
  scales them up to the image (`retina_masks=True` makes them line up pixel for
  pixel with the original). This shows as ragged edges, for example at the bottom of
  the right-hand man in `zidane.jpg`. Good enough to count pixels, not a cut-out.
