import os
import json
import random

import numpy as np
import matplotlib.pyplot as plt

# ===== PATHS =====
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABEL_FILES = [
    os.path.join(BASE, "label_data_0313.json"),
    os.path.join(BASE, "label_data_0531.json"),
    os.path.join(BASE, "label_data_0601.json"),
]

# SAME PARAMS AS generate_curve_labels.py
MIN_POINTS = 12
MIN_VERTICAL_SPAN = 100
ANGLE_THRESH_DEG = 12.0


def classify_straight_or_curve(lanes, h_samples):
    """Same as in generate_curve_labels.py (copy-pasted)."""

    lane_points = []
    for lane in lanes:
        xs, ys = [], []
        for x, y in zip(lane, h_samples):
            if x >= 0:
                xs.append(x)
                ys.append(y)
        if len(xs) >= MIN_POINTS:
            lane_points.append((np.array(xs, np.float32),
                                np.array(ys, np.float32)))

    if not lane_points:
        return 0

    all_x = np.concatenate([lp[0] for lp in lane_points])
    center_x = 0.5 * (all_x.min() + all_x.max())

    best_idx = None
    best_dist = None
    for i, (xs, ys) in enumerate(lane_points):
        dist = abs(xs.mean() - center_x)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = i

    xs, ys = lane_points[best_idx]

    order = np.argsort(ys)
    xs = xs[order]
    ys = ys[order]

    if ys[-1] - ys[0] < MIN_VERTICAL_SPAN:
        return 0

    n = len(xs)
    k = max(5, n // 4)

    top_x, top_y = xs[:k], ys[:k]
    bot_x, bot_y = xs[-k:], ys[-k:]

    At = np.vstack([top_y, np.ones_like(top_y)]).T
    Ab = np.vstack([bot_y, np.ones_like(bot_y)]).T

    mt, bt = np.linalg.lstsq(At, top_x, rcond=None)[0]
    mb, bb = np.linalg.lstsq(Ab, bot_x, rcond=None)[0]

    angle_top = np.arctan(mt)
    angle_bot = np.arctan(mb)
    angle_diff_deg = float(abs(angle_bot - angle_top) * 180.0 / np.pi)

    if angle_diff_deg >= ANGLE_THRESH_DEG:
        return 1
    else:
        return 0


def label_to_str(label: int) -> str:
    return {0: "straight", 1: "curve"}.get(int(label), str(label))


def preview():
    all_entries = []
    for lf in LABEL_FILES:
        if os.path.isfile(lf):
            with open(lf, "r") as f:
                for line in f:
                    if line.strip():
                        all_entries.append(json.loads(line))

    if not all_entries:
        print("No label files found.")
        return

    sample = random.choice(all_entries)

    lanes = sample["lanes"]
    h_samples = sample["h_samples"]
    raw_file = sample["raw_file"]

    label = classify_straight_or_curve(lanes, h_samples)
    label_str = label_to_str(label)

    img_path = os.path.join(BASE, raw_file)
    if not os.path.isfile(img_path):
        print("Image not found:", img_path)
        return

    img = plt.imread(img_path)

    plt.figure(figsize=(10, 5))
    plt.imshow(img)
    plt.title(f"Lane Preview | Classified as: {label_str}")
    plt.axis("off")

    # draw all lane points for context
    for lane in lanes:
        for x, y in zip(lane, h_samples):
            if x >= 0:
                plt.plot(x, y, "r.", markersize=2)

    plt.show()


if __name__ == "__main__":
    preview()
