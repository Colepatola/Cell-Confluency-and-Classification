import os
import cv2
import numpy as np
from tqdm import tqdm
from skimage.measure import regionprops, label
from skimage.io import imread, imsave
import matplotlib.pyplot as plt
import warnings
import argparse

warnings.filterwarnings("ignore", category=UserWarning, module='skimage')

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

parser = argparse.ArgumentParser(description='Extract cell crops from caco2 dataset')
parser.add_argument('--all', action='store_true', help='Extract from all datasets (default: Set_1 only)')
parser.add_argument('--datasets', nargs='+', default=None, help='Specific datasets to extract from')
parser.add_argument('--input_dir', type=str, default=None, help='Direct path to input directory (overrides --datasets)')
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
CROP_DIR = 'data/cell_crops'
os.makedirs(os.path.join(CROP_DIR, 'live'), exist_ok=True)
os.makedirs(os.path.join(CROP_DIR, 'dead'), exist_ok=True)

live_shown = False
dead_shown = False
total_live = 0
total_dead = 0

for dataset in datasets:
    IMAGE_DIR = os.path.join(BASE_DIR, dataset) if BASE_DIR else dataset
    if not os.path.exists(IMAGE_DIR):
        print(f"Skipping {dataset} (not found)")
        continue

    print(f"\nProcessing {dataset}...")
    # Get just the folder name for prefix (handle full paths)
    folder_name = os.path.basename(dataset.rstrip('/'))
    dataset_prefix = folder_name.replace('_', '')[:8]  # Short prefix for filenames

    for filename in tqdm(sorted(os.listdir(IMAGE_DIR))):
        if not filename.endswith('.0.jpg'):
            continue

        base = filename.split('.')[0]

        brightfield = cv2.imread(os.path.join(IMAGE_DIR, filename), cv2.IMREAD_GRAYSCALE)
        green_mask = cv2.imread(os.path.join(MASK_DIR, f"{base}.1.png"), cv2.IMREAD_GRAYSCALE)
        red_mask = cv2.imread(os.path.join(MASK_DIR, f"{base}.2.png"), cv2.IMREAD_GRAYSCALE)

        if green_mask is None or red_mask is None:
            continue

        green_label = label(green_mask)
        red_label = label(red_mask)

        used_coords = set()

        # Extract live (green)
        for region in regionprops(green_label):
            y, x = region.centroid
            x, y = int(x), int(y)
            if (x, y) in used_coords:
                continue
            crop = brightfield[y-16:y+16, x-16:x+16]
            if crop.shape == (32, 32):
                imsave(os.path.join(CROP_DIR, 'live', f"{dataset_prefix}_{base}_live_{x}.png"), crop)
                used_coords.add((x, y))
                total_live += 1
                if not live_shown:
                    plt.figure(figsize=(2, 2))
                    plt.title(f"First Live Cell")
                    plt.imshow(crop, cmap='gray')
                    plt.axis('off')
                    plt.savefig('sample_live.png')
                    plt.close()
                    live_shown = True

        # Extract dead (red)
        for region in regionprops(red_label):
            y, x = region.centroid
            x, y = int(x), int(y)
            if (x, y) in used_coords:
                continue
            crop = brightfield[y-16:y+16, x-16:x+16]
            if crop.shape == (32, 32):
                imsave(os.path.join(CROP_DIR, 'dead', f"{dataset_prefix}_{base}_dead_{x}.png"), crop)
                used_coords.add((x, y))
                total_dead += 1
                if not dead_shown:
                    plt.figure(figsize=(2, 2))
                    plt.title(f"First Dead Cell")
                    plt.imshow(crop, cmap='gray')
                    plt.axis('off')
                    plt.savefig('sample_dead.png')
                    plt.close()
                    dead_shown = True

print(f"\n=== Summary ===")
print(f"Total live crops: {total_live}")
print(f"Total dead crops: {total_dead}")
print(f"Total crops: {total_live + total_dead}")
