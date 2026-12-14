import os

from torch.utils.data import DataLoader

from dataset import TuSimpleLaneDataset, create_splits


BASE = r"D:\ECE 5554- Computer Vision\Project\data\tusimple\archive\TUSimple\train_set"
LABELS_CSV = os.path.join(BASE, "curvature_labels.csv")


def main():
    # 1. Make train/val/test splits
    train_df, val_df, test_df = create_splits(LABELS_CSV)

    print("Train size:", len(train_df))
    print("Val size:", len(val_df))
    print("Test size:", len(test_df))

    # 2. Build a dataset (train split here)
    train_ds = TuSimpleLaneDataset(
        base_dir=BASE,
        df=train_df,
        img_size=(256, 512),  # (H,W) – can change later
        ignore_unknown=True,
    )

    # 3. Wrap in a DataLoader
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=0,   # keep 0 on Windows to avoid issues
    )

    # 4. Fetch one batch
    imgs, masks, labels = next(iter(train_loader))

    print("Image batch shape:", imgs.shape)   # [B,3,H,W]
    print("Mask batch shape:", masks.shape)   # [B,1,H,W]
    print("Labels:", labels)                  # e.g. tensor([0,2,0,1])


if __name__ == "__main__":
    main()
