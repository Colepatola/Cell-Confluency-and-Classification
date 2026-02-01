import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import label
from skimage import morphology
from tqdm import tqdm
import argparse

# All available datasets
ALL_DATASETS = [
    'Set_1_Cam_AO_PI_19_02_16',
    'Set_1_Ctrl_AO_PI_19_02_16',
    'Set_2_Cam_Dio_PI_19_02_16',
    'Set_2_Ctrl_Dio_PI_19_02_16',
    'Set_3_Cam_AO_PI_19_11_15',
    'Set_3_Ctrl_AO_PI_19_11_15',
    'Set_4_Cam_DIO_PI_19_11_15',
    'Set_4_Ctrl_DIO_PI_19_11_15',
]

parser = argparse.ArgumentParser(description='Generate masks from fluorescence images')
parser.add_argument('--all', action='store_true', help='Process all datasets (default: Set_1 only)')
parser.add_argument('--datasets', nargs='+', default=None, help='Specific datasets to process')
parser.add_argument('--input_dir', type=str, default=None, help='Direct path to input directory (overrides --datasets)')
parser.add_argument('--no-clear', action='store_true', help='Do not clear existing masks')
args = parser.parse_args()

# If direct input_dir provided, use that
if args.input_dir:
    datasets = [args.input_dir]
    BASE_DIR = ''  # No base dir needed
elif args.datasets:
    datasets = args.datasets
    BASE_DIR = 'data/caco2_dataset'
elif args.all:
    datasets = ALL_DATASETS
    BASE_DIR = 'data/caco2_dataset'
else:
    datasets = ['Set_1_Cam_AO_PI_19_02_16']
    BASE_DIR = 'data/caco2_dataset'
MASK_DIR = 'data/masks'

# Step 1: Clear old masks (unless --no-clear)
if not args.no_clear:
    if os.path.exists(MASK_DIR):
        shutil.rmtree(MASK_DIR)
os.makedirs(MASK_DIR, exist_ok=True)

total_masks = 0

# Step 2: Generate masks for each dataset
for dataset in datasets:
    INPUT_DIR = os.path.join(BASE_DIR, dataset) if BASE_DIR else dataset
    if not os.path.exists(INPUT_DIR):
        print(f"Skipping {dataset} (not found)")
        continue

    print(f"\nProcessing {dataset}...")

    for filename in tqdm(sorted(os.listdir(INPUT_DIR))):
        if filename.endswith('.1.jpg') or filename.endswith('.2.jpg'):
            img_path = os.path.join(INPUT_DIR, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            _, thresh = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)
            cleaned = morphology.remove_small_objects(thresh > 0, min_size=30)
            labeled = label(cleaned)

            out_name = filename.replace('.jpg', '.png')
            out_path = os.path.join(MASK_DIR, out_name)
            cv2.imwrite(out_path, labeled.astype(np.uint8))
            total_masks += 1

print(f"\n=== Summary ===")
print(f"Total masks generated: {total_masks}")
