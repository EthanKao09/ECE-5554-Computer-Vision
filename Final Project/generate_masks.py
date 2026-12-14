import json
import os
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm

# ==== PATHS ====
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"

LABEL_FILES = [
    os.path.join(BASE, "label_data_0313.json"),
    os.path.join(BASE, "label_data_0531.json"),
    os.path.join(BASE, "label_data_0601.json"),
]

CLIPS_DIR = os.path.join(BASE, "clips")
MASKS_DIR = os.path.join(BASE, "masks")

os.makedirs(MASKS_DIR, exist_ok=True)

# TuSimple images are 720 x 1280
IMG_H, IMG_W = 720, 1280

# Thickness (in pixels) of drawn lane lines in the mask
LANE_THICKNESS = 5


def create_mask_from_annotation(ann: dict) -> np.ndarray:
    """
    ann: one JSON line parsed as dict, with keys:
         'raw_file', 'h_samples', 'lanes'
    Returns: binary mask (H, W) with lane pixels = 1, background = 0.
    """
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    h_samples = ann["h_samples"]   # list of y-coordinates
    lanes = ann["lanes"]           # list of lists of x-coordinates

    for lane in lanes:
        # Collect all valid (x, y) points for this lane
        pts = []
        for x, y in zip(lane, h_samples):
            if x is None or x < 0:
                continue
            if 0 <= x < IMG_W and 0 <= y < IMG_H:
                pts.append((int(x), int(y)))

        # Draw continuous lines between consecutive points
        for i in range(1, len(pts)):
            cv2.line(mask, pts[i - 1], pts[i], color=1, thickness=LANE_THICKNESS)

    return mask


def ensure_mask_dir_for_raw(raw_file: str) -> str:
    """
    Given 'clips/0313-1/60/40/20.jpg',
    returns output path 'masks/0313-1/60/40/20.png'
    and makes directories if needed.
    """
    # Remove leading 'clips/'
    rel_path = raw_file.split("clips/")[-1]
    # Change extension to .png
    rel_path = os.path.splitext(rel_path)[0] + ".png"

    mask_path = os.path.join(MASKS_DIR, rel_path)
    mask_dir = os.path.dirname(mask_path)
    os.makedirs(mask_dir, exist_ok=True)

    return mask_path


def process_label_file(label_path: str):
    print(f"Processing {label_path}...")
    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in tqdm(lines):
        ann = json.loads(line.strip())
        raw_file = ann["raw_file"]  # e.g., 'clips/0313-1/60/40/20.jpg'

        # Create mask
        mask = create_mask_from_annotation(ann)

        # Convert to 0/255 for saving as PNG
        mask_img = (mask * 255).astype(np.uint8)

        # Build save path & save
        out_path = ensure_mask_dir_for_raw(raw_file)
        cv2.imwrite(out_path, mask_img)


def main():
    for lf in LABEL_FILES:
        if os.path.exists(lf):
            process_label_file(lf)
        else:
            print(f"WARNING: label file not found: {lf}")


if __name__ == "__main__":
    main()
