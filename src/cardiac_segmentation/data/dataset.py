
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from cardiac_segmentation.data.preprocessing import preprocess_sample


class CardiacSegmentationDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        image_dir,
        mask_dir,
        split="train",
        threshold=127,
    ):

        self.manifest_path = Path(manifest_path)
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.threshold = threshold

        # Load split manifest
        self.manifest = pd.read_csv(self.manifest_path)

        # Select requested split
        self.manifest = self.manifest[
            self.manifest["split"] == split
        ].reset_index(drop=True)

        if len(self.manifest) == 0:
            raise ValueError(f"No samples found for split: {split}")

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):

        row = self.manifest.iloc[index]

        image_id = row["image_id"]

        image_path = self.image_dir / f"{image_id}.png"
        mask_path = self.mask_dir / f"{image_id}.png"

        image, mask = preprocess_sample(
            image_path,
            mask_path,
            threshold=self.threshold,
        )

        # Convert NumPy arrays into PyTorch tensors
        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        return image, mask
