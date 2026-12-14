import os
from typing import Tuple

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from sklearn.model_selection import train_test_split


class TuSimpleLaneDataset(Dataset):

    def __init__(
        self,
        base_dir: str,
        df: pd.DataFrame,
        img_size: Tuple[int, int] = (256, 512),  # (H, W)
        ignore_unknown: bool = True,
        transform=None,
        mask_transform=None,
    ):
        """
        base_dir: path to 'data/tusimple'
        df:       DataFrame with columns ['raw_file', 'label']
        img_size: (H, W) to resize images and masks
        ignore_unknown: drop rows with label == -1 if True
        """
        self.base_dir = base_dir

        if ignore_unknown:
            df = df[df["label"] != -1].reset_index(drop=True)

        self.df = df.reset_index(drop=True)
        self.img_size = img_size

        # Image transforms
        if transform is None:
            self.img_transform = T.Compose([
                T.Resize(self.img_size),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            self.img_transform = transform

        # Mask transforms (use NEAREST to avoid interpolation artifacts)
        if mask_transform is None:
            self.mask_transform = T.Compose([
                T.Resize(self.img_size, interpolation=Image.NEAREST),
                T.ToTensor(),   # -> [1,H,W] float in [0,1]
            ])
        else:
            self.mask_transform = mask_transform

    def __len__(self) -> int:
        return len(self.df)

    def _get_paths(self, raw_file: str):
        """
        raw_file: e.g. 'clips/0313-1/60/40/20.jpg'
        returns (image_path, mask_path)
        """
        img_path = os.path.join(self.base_dir, raw_file)

        # Under masks/ we mirror clips/ structure
        rel = raw_file.split("clips/")[-1]
        mask_rel = os.path.splitext(rel)[0] + ".png"
        mask_path = os.path.join(self.base_dir, "masks", mask_rel)

        return img_path, mask_path

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        raw_file = row["raw_file"]
        label = int(row["label"])

        img_path, mask_path = self._get_paths(raw_file)

        # --- load image ---
        img = Image.open(img_path).convert("RGB")
        img = self.img_transform(img)   # [3,H,W]

        # --- load mask ---
        mask = Image.open(mask_path).convert("L")  # grayscale
        mask = self.mask_transform(mask)           # [1,H,W] in [0,1]
        mask = (mask > 0.5).float()                # binarize -> {0,1}

        label = torch.tensor(label, dtype=torch.long)

        return img, mask, label


def create_splits(
    labels_csv: str,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
):

    df = pd.read_csv(labels_csv)

    # Only use rows with valid labels for splitting
    df_valid = df[df["label"] != -1].reset_index(drop=True)

    # First: train vs (val+test)
    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df_valid,
        test_size=temp_size,
        stratify=df_valid["label"],
        shuffle=True,
        random_state=random_state,
    )

    # Second: split temp into val and test
    val_ratio = val_size / temp_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_ratio,
        stratify=temp_df["label"],
        shuffle=True,
        random_state=random_state,
    )

    # Reset indices to be clean
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return train_df, val_df, test_df
