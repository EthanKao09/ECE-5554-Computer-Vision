import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TuSimpleLaneDataset, create_splits
from model import LaneNetLike

BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABELS_CSV = os.path.join(BASE, "curvature_labels.csv")
OUTPUT_DIR = r"D:\ECE 5554- Computer Vision\Project\outputs"

IMG_SIZE = (192, 384)
BATCH_SIZE = 2
NUM_WORKERS = 0


def label_to_str(idx: int) -> str:
    mapping = {0: "straight", 1: "curve"}
    return mapping.get(idx, f"unknown({idx})")


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ----- dataset -----
    _, _, test_df = create_splits(LABELS_CSV)
    test_ds = TuSimpleLaneDataset(BASE, test_df, img_size=IMG_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS)
    print(f"Test samples: {len(test_ds)}")

    # ----- model -----
    model = LaneNetLike(num_curve_classes=2, pretrained=False).to(device)
    best_model_path = os.path.join(OUTPUT_DIR, "lanenet_like_best.pth")
    state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from: {best_model_path}")

    # ----- accumulators -----
    total_pixels = 0
    correct_pixels = 0

    total_intersection_lane = 0.0
    total_union_lane = 0.0
    total_dice_num = 0.0
    total_dice_den = 0.0

    # for 2-class (background + lane) mIoU
    total_intersection_bg = 0.0
    total_union_bg = 0.0

    # how many lane pixels exist in GT and in preds?
    total_gt_lane = 0.0
    total_pred_lane = 0.0

    confusion = np.zeros((2, 2), dtype=np.int64)
    eps = 1e-7

    with torch.no_grad():
        for imgs, masks, labels in test_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)          # [B,1,H,W] in {0,1}
            labels = labels.to(device)

            seg_logits, curve_logits = model(imgs)
            probs = torch.sigmoid(seg_logits)
            preds = (probs > 0.5).float()     # [B,1,H,W]

            # ---- pixel accuracy ----
            total_pixels += masks.numel()
            correct_pixels += (preds == masks).sum().item()

            # flatten & boolean
            preds_flat = (preds.view(-1) > 0.5)
            masks_flat = (masks.view(-1) > 0.5)

            # lane-only IoU & Dice
            inter_lane = (preds_flat & masks_flat).sum().item()
            union_lane = (preds_flat | masks_flat).sum().item()

            total_intersection_lane += inter_lane
            total_union_lane += union_lane

            total_gt_lane += masks_flat.sum().item()
            total_pred_lane += preds_flat.sum().item()

            total_dice_num += 2.0 * inter_lane
            total_dice_den += preds_flat.sum().item() + masks_flat.sum().item()

            # background IoU (for 2-class mIoU)
            bg_preds = ~preds_flat
            bg_masks = ~masks_flat
            inter_bg = (bg_preds & bg_masks).sum().item()
            union_bg = (bg_preds | bg_masks).sum().item()

            total_intersection_bg += inter_bg
            total_union_bg += union_bg

            # ---- curvature confusion matrix ----
            curve_pred = torch.argmax(curve_logits, dim=1)  # [B]
            for gt, pr in zip(labels.view(-1), curve_pred.view(-1)):
                g = int(gt.item())
                p = int(pr.item())
                if 0 <= g < 2 and 0 <= p < 2:
                    confusion[g, p] += 1

    # ----- segmentation metrics -----
    pixel_acc = correct_pixels / (total_pixels + eps)

    # lane-only IoU/Dice
    if total_union_lane > 0:
        mean_iou_lane = total_intersection_lane / (total_union_lane + eps)
    else:
        mean_iou_lane = 0.0

    if total_dice_den > 0:
        dice_lane = total_dice_num / (total_dice_den + eps)
    else:
        dice_lane = 0.0

    # 2-class mIoU (background & lane)
    iou_bg = total_intersection_bg / (total_union_bg + eps)
    iou_lane = mean_iou_lane
    miou_2class = 0.5 * (iou_bg + iou_lane)

    # ----- curvature metrics -----
    total_cls = confusion.sum()
    cls_acc = (np.trace(confusion) / (total_cls + eps)) if total_cls > 0 else 0.0

    per_class_acc = {}
    for i in range(2):
        gt_count = confusion[i, :].sum()
        per_class_acc[i] = (
            confusion[i, i] / (gt_count + eps) if gt_count > 0 else 0.0
        )

    # ----- print results -----
    print("\n==== Segmentation metrics ====")
    print(f"Pixel accuracy        : {pixel_acc:.4f}")
    print(f"Lane-only IoU         : {mean_iou_lane:.4f}")
    print(f"Lane-only Dice        : {dice_lane:.4f}")
    print(f"2-class mIoU (bg&lane): {miou_2class:.4f}")
    print(f"Total GT lane pixels  : {total_gt_lane:.0f}")
    print(f"Total Pred lane pixels: {total_pred_lane:.0f}")

    print("\n==== Curvature classification metrics (0=straight, 1=curve) ====")
    print("Confusion matrix (rows = GT, cols = Pred):")
    print("          Pred straight   Pred curve")
    print(f"GT straight   {confusion[0,0]:12d} {confusion[0,1]:11d}")
    print(f"GT curve      {confusion[1,0]:12d} {confusion[1,1]:11d}")
    print(f"\nOverall accuracy: {cls_acc:.4f}")
    print(
        f"Class-wise accuracy: "
        f"straight={per_class_acc[0]:.4f}, curve={per_class_acc[1]:.4f}"
    )


if __name__ == "__main__":
    evaluate()
