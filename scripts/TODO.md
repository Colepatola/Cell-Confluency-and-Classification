# StemSight Cell Analysis - TODO

## Current Status

### Completed
- [x] iPSC live/dead classifier trained (100% validation accuracy)
- [x] Combined GUI with Defined Bioscience branding
- [x] Integrated Sai's confluency analysis
- [x] Test data included for teammates (40 images)

### Next Steps
- [ ] Test combined GUI (both tabs)
- [ ] Test iPSC classifier on actual sponsor images
- [ ] Get sponsor feedback on accuracy
- [ ] Plan full pipeline (confluency + segmentation + live/dead)

---

## File Organization

### Core Scripts
- `stemsight_gui.py` - **Main GUI** (start here)
- `run_pipeline.py` - Live/dead classification logic
- `train_classifier.py` - Model training
- `confluency.py` - Confluency calculation (from Sai/ccEstimate)

### Utilities
- `convert_ipsc_dataset.py` - ETH iPSC data conversion
- `extract_crops.py` - Extract cell crops
- `generate_masks.py` - Generate masks

### Legacy (not actively used)
- `live_dead_gui.py` - Original single-purpose GUI

---

## Data Organization

```
data/
├── ipsc_test_small/     # 40 test images (in git)
├── test_output/         # Classification output (gitignored)
├── confluency_output/   # Confluency output (gitignored)
└── _archived/           # Unused datasets (gitignored)
```

---

## How to Run

```bash
# Main GUI
python scripts/stemsight_gui.py

# Train new model (if needed)
python scripts/train_classifier.py --dataset ipsc
```

---

## Integration Notes

Both tools are now in one GUI but work independently:
- **Live/Dead**: Works on pre-cropped single-cell images
- **Confluency**: Works on full microscopy images

For a future full pipeline combining both, we need:
1. Segmentation step to extract individual cells from full images
2. Then run live/dead on each extracted cell
