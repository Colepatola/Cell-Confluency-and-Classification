# StemSight Cell Analysis

Combined GUI tool for iPSC cell analysis:
- **Live/Dead Classification** - Classifies individual cells as live or dead
- **Confluency Analysis** - Estimates cell culture coverage percentage

## Quick Start

```bash
# Install dependencies
pip install torch torchvision qtpy pyqt5 opencv-python pandas pillow

# Run the GUI
python scripts/stemsight_gui.py
```

## Features

### Tab 1: Live/Dead Classification
- Classifies pre-cropped iPSC cell images based on morphology
- Uses ResNet-18 trained on ETH iPSC dataset (100% validation accuracy)
- Outputs CSV with predictions and annotated images

### Tab 2: Confluency Analysis
- Estimates what percentage of a culture plate is covered by cells
- Based on ccEstimate algorithm (ported from R to Python)
- Outputs confluency percentages and overlay images

## Project Structure

```
cellpose_plus/
├── scripts/
│   ├── stemsight_gui.py      # Main GUI (start here)
│   ├── run_pipeline.py       # Classification pipeline
│   ├── train_classifier.py   # Model training
│   ├── confluency.py         # Confluency algorithm
│   └── TODO.md               # Task tracking
├── data/
│   └── ipsc_test_small/      # 40 test images (20 live, 20 dead)
└── live_dead_classifier_ipsc.pth  # Trained model
```

## Test Data

The `data/ipsc_test_small/` folder contains 40 pre-cropped cell images for testing:
- 20 live cells (filenames start with `Cell_`)
- 20 dead cells (filenames start with `DyingCell_`)

## Team

Part of the StemSight Capstone project for Defined Bioscience.
