import json
import cv2
import os
import matplotlib.pyplot as plt

# Path to your dataset
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"

# Load one JSON line
json_path = os.path.join(BASE, "label_data_0313.json")

with open(json_path, "r") as f:
    first_line = f.readline()

data = json.loads(first_line)

print("Raw file:", data["raw_file"])
print("h_samples length:", len(data["h_samples"]))
print("lanes count:", len(data["lanes"]))

# Load the image
img_path = os.path.join(BASE, data["raw_file"])
img = cv2.imread(img_path)

print("Image shape:", img.shape)

# Convert to RGB for plotting
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("TuSimple Image Loaded Successfully")
plt.axis("off")
plt.show()

# Overlay lane points onto the image
overlay = img_rgb.copy()

for lane in data["lanes"]:
    for x, y in zip(lane, data["h_samples"]):
        if x != -2:
            cv2.circle(overlay, (x, y), 3, (255, 0, 0), -1)

plt.imshow(overlay)
plt.title("Labeled Lane Points")
plt.axis("off")
plt.show()

