
from pathlib import Path

import cv2
import numpy as np


def preprocess_sample(
    image_path: str | Path,
    mask_path: str | Path,
    threshold: int = 127,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess one X-ray image and its segmentation mask."""

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(image_path)

    if mask is None:
        raise FileNotFoundError(mask_path)

    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask shape mismatch: {image.shape} vs {mask.shape}"
        )

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    image = image.astype(np.float32) / 255.0
    mask = (mask >= threshold).astype(np.float32)

    image = np.expand_dims(image, axis=0)
    mask = np.expand_dims(mask, axis=0)

    return image, mask
