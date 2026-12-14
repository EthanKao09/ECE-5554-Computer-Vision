import os
import json
import numpy as np
import pandas as pd

# ===== PATHS =====
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABEL_FILES = [
    os.path.join(BASE, "label_data_0313.json"),
    os.path.join(BASE, "label_data_0531.json"),
    os.path.join(BASE, "label_data_0601.json"),
]
OUT_CSV = os.path.join(BASE, "curvature_labels.csv")

# ===== CLASSIFIER PARAMS =====
MIN_POINTS = 12        # need at least this many points on the middle lane
MIN_VERTICAL_SPAN = 100 # pixels in y from top to bottom of that lane
ANGLE_THRESH_DEG = 12.0 # if direction changes more than this -> curve


def classify_straight_or_curve(lanes, h_samples):
    """
    lanes: list of lane lists (x positions or -2 if missing)
    h_samples: list of y positions

    Returns:
        0 = straight
        1 = curve

    Strategy:
      * Collect valid (x,y) for each lane.
      * Pick the lane whose mean x is closest to "road center".
      * Sort that lane by y (top to bottom).
      * If the lane doesn't span enough vertical distance -> straight.
      * Fit a line to the top segment and bottom segment.
      * Compare their angles; if they differ a lot -> curve.
    """

    lane_points = []

    # Collect per-lane points
    for lane in lanes:
        xs, ys = [], []
        for x, y in zip(lane, h_samples):
            if x >= 0:      # TuSimple uses -2 for missing
                xs.append(x)
                ys.append(y)
        if len(xs) >= MIN_POINTS:
            lane_points.append((np.array(xs, np.float32),
                                np.array(ys, np.float32)))

    # If no decent lanes, just call it straight
    if not lane_points:
        return 0

    # Estimate road center in x
    all_x = np.concatenate([lp[0] for lp in lane_points])
    center_x = 0.5 * (all_x.min() + all_x.max())

    # Choose lane whose mean x is closest to center_x
    best_idx = None
    best_dist = None
    for i, (xs, ys) in enumerate(lane_points):
        dist = abs(xs.mean() - center_x)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = i

    xs, ys = lane_points[best_idx]

    # Sort by y (top -> bottom)
    order = np.argsort(ys)
    xs = xs[order]
    ys = ys[order]

    # Check vertical coverage
    if ys[-1] - ys[0] < MIN_VERTICAL_SPAN:
        return 0  # not enough visible lane to judge, call straight

    n = len(xs)
    k = max(5, n // 4)  # points used in top and bottom segments

    top_x, top_y = xs[:k], ys[:k]
    bot_x, bot_y = xs[-k:], ys[-k:]

    # Fit lines x = m*y + b for top and bottom
    At = np.vstack([top_y, np.ones_like(top_y)]).T
    Ab = np.vstack([bot_y, np.ones_like(bot_y)]).T

    mt, bt = np.linalg.lstsq(At, top_x, rcond=None)[0]
    mb, bb = np.linalg.lstsq(Ab, bot_x, rcond=None)[0]

    # Convert slopes to angles (in radians), then difference in degrees
    angle_top = np.arctan(mt)
    angle_bot = np.arctan(mb)
    angle_diff_deg = float(abs(angle_bot - angle_top) * 180.0 / np.pi)

    if angle_diff_deg >= ANGLE_THRESH_DEG:
        return 1  # curve
    else:
        return 0  # straight


def main():
    rows = []

    for lf in LABEL_FILES:
        if not os.path.isfile(lf):
            print(f"WARNING: label file not found: {lf}")
            continue

        print(f"Processing: {lf}")
        with open(lf, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                data = json.loads(line)

                lanes = data["lanes"]
                h_samples = data["h_samples"]
                raw_file = data["raw_file"]

                label = classify_straight_or_curve(lanes, h_samples)
                rows.append({"raw_file": raw_file, "label": label})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} labels to {OUT_CSV}")
    print("Label counts (0=straight, 1=curve):")
    print(df["label"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
