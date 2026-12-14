import os
from time import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import TuSimpleLaneDataset, create_splits
from model import LaneNetLike


# ===== PATHS =====
BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABELS_CSV = os.path.join(BASE, "curvature_labels.csv")
OUTPUT_DIR = r"D:\ECE 5554- Computer Vision\Project\outputs"


# ===== DataLoader Builder =====
def get_dataloaders(
    img_size=(192, 384),
    batch_size=2,
    num_workers=0,
):
    train_df, val_df, test_df = create_splits(LABELS_CSV)

    train_ds = TuSimpleLaneDataset(BASE, train_df, img_size=img_size)
    val_ds = TuSimpleLaneDataset(BASE, val_df, img_size=img_size)
    test_ds = TuSimpleLaneDataset(BASE, test_df, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


# ===== Train Function =====
def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ----- Load Data -----
    train_loader, val_loader, test_loader = get_dataloaders(
        img_size=(192, 384),
        batch_size=2,
        num_workers=0
    )

    # ----- Model -----
    model = LaneNetLike(num_curve_classes=2, pretrained=True).to(device)


    # ----- Loss Functions -----
    seg_criterion = nn.BCEWithLogitsLoss()
    cls_criterion = nn.CrossEntropyLoss()

    # Loss weights
    seg_loss_weight = 1.0
    cls_loss_weight = 2.0

    # ----- Optimizer -----
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # ----- Training Settings -----
    num_epochs = 7
    best_val_loss = float("inf")
    best_model_path = os.path.join(OUTPUT_DIR, "lanenet_like_best.pth")

    # Optional: speed testing (use None for full dataset)
    max_batches = None        # e.g., set to 50 for fast debugging

    # ===== MAIN TRAIN LOOP =====
    for epoch in range(1, num_epochs + 1):
        t0 = time()
        model.train()
        running_loss = 0.0

        for batch_idx, (imgs, masks, labels) in enumerate(train_loader):
            imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)

            optimizer.zero_grad()
            seg_logits, curve_logits = model(imgs)

            seg_loss = seg_criterion(seg_logits, masks)
            cls_loss = cls_criterion(curve_logits, labels)
            loss = seg_loss_weight * seg_loss + cls_loss_weight * cls_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

            # ===== PROGRESS PRINT EVERY 50 BATCHES =====
            if batch_idx == 0 or (batch_idx + 1) % 50 == 0:
                print(f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

            # ===== OPTIONAL SHORT EPOCH =====
            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

        avg_train_loss = running_loss / len(train_loader.dataset)

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        correct_cls = 0
        total_cls = 0

        with torch.no_grad():
            for imgs, masks, labels in val_loader:
                imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
                seg_logits, curve_logits = model(imgs)

                seg_loss = seg_criterion(seg_logits, masks)
                cls_loss = cls_criterion(curve_logits, labels)
                loss = seg_loss_weight * seg_loss + cls_loss_weight * cls_loss

                val_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(curve_logits, dim=1)

                correct_cls += (preds == labels).sum().item()
                total_cls += labels.size(0)

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct_cls / total_cls

        dt = time() - t0
        print(f"Epoch {epoch:02d}/{num_epochs} - train loss: {avg_train_loss:.4f} - val loss: {avg_val_loss:.4f} - val cls acc: {val_acc:.3f} - time: {dt:.1f}s")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Saved new best model to {best_model_path}")

    # ===== FINAL TEST EVAL =====
    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    test_loss = 0.0
    correct_cls = 0
    total_cls = 0

    with torch.no_grad():
        for imgs, masks, labels in test_loader:
            imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
            seg_logits, curve_logits = model(imgs)

            seg_loss = seg_criterion(seg_logits, masks)
            cls_loss = cls_criterion(curve_logits, labels)
            loss = seg_loss_weight * seg_loss + cls_loss_weight * cls_loss

            test_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(curve_logits, dim=1)
            correct_cls += (preds == labels).sum().item()
            total_cls += labels.size(0)

    print(f"Test loss: {test_loss/len(test_loader.dataset):.4f} - Test acc: {correct_cls/total_cls:.3f}")


if __name__ == "__main__":
    train()
