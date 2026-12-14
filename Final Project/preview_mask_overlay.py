import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
CLIPS_DIR = os.path.join(BASE, "clips")
MASKS_DIR = os.path.join(BASE, "masks")


def find_any_mask():
    """Pick a random mask file from masks/."""
    mask_files = []
    for root, dirs, files in os.walk(MASKS_DIR):
        for f in files:
            if f.endswith(".png"):
                mask_files.append(os.path.join(root, f))
    if not mask_files:
        raise RuntimeError("No mask files found. Did you run generate_masks.py?")
    return random.choice(mask_files)


def main():
    mask_path = find_any_mask()
    print("Using mask:", mask_path)

    # Derive the corresponding image path:
    # mask: masks/0313-1/60/40/20.png
    # img : clips/0313-1/60/40/20.jpg
    rel = mask_path.split("masks" + os.sep)[-1]
    img_rel = os.path.splitext(rel)[0] + ".jpg"
    img_path = os.path.join(CLIPS_DIR, img_rel)

    print("Image path:", img_path)

    # Load image and mask
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Create a red overlay where mask == 255
    overlay = img_rgb.copy()
    overlay[mask == 255] = [255, 0, 0]  # red lanes

    alpha = 0.5
    blended = cv2.addWeighted(img_rgb, 1 - alpha, overlay, alpha, 0)

    # Plot
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(img_rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Mask Overlay")
    plt.imshow(blended)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
