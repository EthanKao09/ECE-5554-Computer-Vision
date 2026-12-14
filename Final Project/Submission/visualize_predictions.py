import os
import random

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import TuSimpleLaneDataset, create_splits
from model import LaneNetLike

BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABELS_CSV = os.path.join(BASE, "curvature_labels.csv")
OUTPUT_DIR = r"D:\ECE 5554- Computer Vision\Project\outputs"
VIS_DIR = os.path.join(OUTPUT_DIR, "vis")


def denormalize(img_tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor * std + mean
    return img.clamp(0.0, 1.0)


def label_to_str(label: int) -> str:
    mapping = {0: "straight", 1: "curve"}
    return mapping.get(int(label), f"unknown({label})")


def visualize_samples(num_samples: int = 24):
    os.makedirs(VIS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load splits
    _, _, test_df = create_splits(LABELS_CSV)
    test_ds = TuSimpleLaneDataset(BASE, test_df, img_size=(192, 384))

    # Load trained model
    model = LaneNetLike(num_curve_classes=2, pretrained=False).to(device)
    best_model_path = os.path.join(OUTPUT_DIR, "lanenet_like_best.pth")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    print(f"Loaded model weights from: {best_model_path}")

    # Pick random samples
    indices = random.sample(range(len(test_ds)), k=min(num_samples, len(test_ds)))

    for i, idx in enumerate(indices):
        img, mask_gt, label_gt = test_ds[idx]
        img_batch = img.unsqueeze(0).to(device)

        with torch.no_grad():
            seg_logits, curve_logits = model(img_batch)
            seg_pred = torch.sigmoid(seg_logits)[0, 0].cpu()
            label_pred = torch.argmax(curve_logits, dim=1).item()

        # Prepare display
        img_vis = denormalize(img).permute(1, 2, 0).cpu().numpy()
        mask_gt_np = mask_gt[0].cpu().numpy()
        mask_pred_np = (seg_pred > 0.5).float().numpy()

        overlay = img_vis.copy()
        overlay[:, :, 0][mask_pred_np == 1] = 1.0
        overlay[:, :, 1][mask_pred_np == 1] *= 0.4
        overlay[:, :, 2][mask_pred_np == 1] *= 0.4

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        axes[0].imshow(img_vis)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(img_vis)
        axes[1].imshow(mask_gt_np, cmap="jet", alpha=0.5)
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(f"Pred: {label_to_str(label_pred)}   GT: {label_to_str(label_gt)}")
        axes[2].axis("off")

        plt.tight_layout()
        out_path = os.path.join(
            VIS_DIR,
            f"sample_{i}_idx_{idx}_gt_{label_to_str(label_gt)}_pred_{label_to_str(label_pred)}.png"
        )
        plt.savefig(out_path)
        plt.close(fig)

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    visualize_samples(num_samples=50)
