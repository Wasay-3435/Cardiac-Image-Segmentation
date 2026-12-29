
import torch


def dice_coefficient(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate Dice coefficient for binary segmentation.

    Args:
        predictions: Raw model logits.
        targets: Binary ground-truth masks.
        threshold: Probability threshold for binary predictions.
        smooth: Small constant to prevent division by zero.

    Returns:
        Dice coefficient between 0 and 1.
    """

    # Convert raw logits into probabilities
    probabilities = torch.sigmoid(predictions)

    # Convert probabilities into binary masks
    predicted_masks = (probabilities >= threshold).float()

    # Flatten predictions and targets
    predicted_masks = predicted_masks.reshape(-1)
    targets = targets.reshape(-1)

    # Calculate intersection
    intersection = (predicted_masks * targets).sum()

    # Calculate Dice coefficient
    dice = (
        (2.0 * intersection + smooth)
        / (predicted_masks.sum() + targets.sum() + smooth)
    )

    return dice


def intersection_over_union(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) for binary segmentation.

    Args:
        predictions: Raw model logits.
        targets: Binary ground-truth masks.
        threshold: Probability threshold for binary predictions.
        smooth: Small constant to prevent division by zero.

    Returns:
        IoU score between 0 and 1.
    """

    # Convert raw logits into probabilities
    probabilities = torch.sigmoid(predictions)

    # Convert probabilities into binary masks
    predicted_masks = (probabilities >= threshold).float()

    # Flatten predictions and targets
    predicted_masks = predicted_masks.reshape(-1)
    targets = targets.reshape(-1)

    # Calculate intersection and union
    intersection = (predicted_masks * targets).sum()
    union = predicted_masks.sum() + targets.sum() - intersection

    # Calculate IoU
    iou = (intersection + smooth) / (union + smooth)

    return iou
