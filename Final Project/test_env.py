import torch
import cv2
import numpy as np

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

img = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(
    img,
    "Lane Project Ready",
    (50, 240),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 255, 255),
    2
)
print("OpenCV OK, test image shape:", img.shape)
