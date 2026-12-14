import os
import random

import torch
import matplotlib.pyplot as plt

from dataset import TuSimpleLaneDataset, create_splits
from model import LaneNetLike

# ---- paths (match your other scripts) ----
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABELS_CSV = os.path.join(BASE, "curvature_labels.csv")
OUTPUT_DIR = r"D:\ECE 5554- Computer Vision\Project\outputs"
VIS_ERR_DIR = os.path.join(OUTPUT_DIR, "vis_errors")


IMG_SIZE = (192, 384)  # must match training


def denormalize(img_tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor * std + mean
    return img.clamp(0.0, 1.0)


def label_to_str(label: int) -> str:
    mapping = {0: "straight", 1: "curve"}
    return mapping.get(int(label), f"unknown({label})")


def visualize_misclassified(max_samples: int = 24):
    os.makedirs(VIS_ERR_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ----- load test set -----
    _, _, test_df = create_splits(LABELS_CSV)
    test_ds = TuSimpleLaneDataset(BASE, test_df, img_size=IMG_SIZE)
    print(f"Test dataset size: {len(test_ds)}")

    # ----- load best model -----
    model = LaneNetLike(num_curve_classes=2, pretrained=False).to(device)
    best_model_path = os.path.join(OUTPUT_DIR, "lanenet_like_best.pth")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    print(f"Loaded weights from: {best_model_path}")

    # ----- collect all misclassified indices -----
    mis_indices = []

    with torch.no_grad():
        for idx in range(len(test_ds)):
            img, mask_gt, label_gt = test_ds[idx]
            img_batch = img.unsqueeze(0).to(device)

            seg_logits, curve_logits = model(img_batch)
            label_pred = torch.argmax(curve_logits, dim=1).item()

            if label_pred != int(label_gt):
                mis_indices.append((idx, int(label_gt), int(label_pred)))

    print(f"Total misclassified examples in test set: {len(mis_indices)}")

    if not mis_indices:
        print("No misclassified samples found. 🎉")
        return

    # pick up to max_samples misclassified examples
    sampled = random.sample(
        mis_indices,
        k=min(max_samples, len(mis_indices))
    )

    # ----- visualize each misclassified example -----
    for i, (idx, gt_label, pred_label) in enumerate(sampled):
        img, mask_gt, _ = test_ds[idx]
        img_batch = img.unsqueeze(0).to(device)

        with torch.no_grad():
            seg_logits, _ = model(img_batch)
            seg_pred = torch.sigmoid(seg_logits)[0, 0].cpu()

        img_vis = denormalize(img).permute(1, 2, 0).cpu().numpy()
        mask_gt_np = mask_gt[0].cpu().numpy()
        mask_pred_np = (seg_pred > 0.5).float().numpy()

        # create overlay for predicted mask
        overlay = img_vis.copy()
        red = overlay[:, :, 0]
        green = overlay[:, :, 1]
        blue = overlay[:, :, 2]
        alpha = 0.6
        red[mask_pred_np == 1] = 1.0
        green[mask_pred_np == 1] *= (1.0 - alpha)
        blue[mask_pred_np == 1] *= (1.0 - alpha)
        overlay[:, :, 0] = red
        overlay[:, :, 1] = green
        overlay[:, :, 2] = blue

        # plot: original, GT mask, Pred mask + labels
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img_vis)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(img_vis)
        axes[1].imshow(mask_gt_np, cmap="jet", alpha=0.5)
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis("off")

        title = f"Pred mask | GT: {label_to_str(gt_label)}, Pred: {label_to_str(pred_label)}"
        axes[2].imshow(overlay)
        axes[2].set_title(title)
        axes[2].axis("off")

        plt.tight_layout()
        out_path = os.path.join(
            VIS_ERR_DIR,
            f"error_{i}_idx_{idx}_gt_{label_to_str(gt_label)}_pred_{label_to_str(pred_label)}.png"
        )
        plt.savefig(out_path)
        plt.close(fig)

        print(f"Saved misclassified visualization to: {out_path}")


if __name__ == "__main__":
    visualize_misclassified(max_samples=24)
