# StemSight Cell Analysis - Usage Guide

## Quick Start

```bash
python scripts/stemsight_gui.py
```

This launches the combined GUI with two analysis tabs.

---

## Tab 1: Live/Dead Classification

Classifies individual iPSC cell images as live or dead based on morphology.

**Input:** Folder of pre-cropped cell images (.jpg, .png, .tif)

**Output:**
- `classification_results.csv` - Predictions with confidence scores
- `*_annotated.png` - Images with colored borders (green=live, red=dead)

**Test data:** `data/ipsc_test_small/` (40 images included)

---

## Tab 2: Confluency Analysis

Estimates what percentage of a culture plate is covered by cells.

**Input:** Single image or folder of full microscopy images

**Output:**
- `confluency_results.csv` - Confluency percentages
- `*_overlay.png` - Images showing detected cell regions
- `*_mask.png` - Binary masks

**Sample data:** Use images from `../StemSight-MVP/inst/extdata/` if available

---

## Model

| Model | Accuracy | File |
|-------|----------|------|
| iPSC Live/Dead | 100% | `live_dead_classifier_ipsc.pth` |

---

## Training a New Model

If you need to retrain on new data:

```bash
python scripts/train_classifier.py --dataset ipsc
```

Training data should be organized as:
```
data/ipsc_cell_crops/
├── live/    # Live cell images
└── dead/    # Dead cell images
```

---

## Dependencies

```bash
pip install torch torchvision qtpy pyqt5 opencv-python pandas pillow numpy
```
