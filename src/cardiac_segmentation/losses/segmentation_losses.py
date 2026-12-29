import torch
import torch.nn as nn


class BCELoss(nn.Module):
    """
    Binary Cross-Entropy loss for binary segmentation.

    Expects raw logits as predictions and binary masks as targets.
    """

    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):
        return self.loss(predictions, targets)
    
class DiceLoss(nn.Module):
    """
    Dice loss for binary image segmentation.

    Converts raw logits into probabilities using sigmoid.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):

        probabilities = torch.sigmoid(predictions)

        probabilities = probabilities.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probabilities * targets).sum()

        dice_score = (
            (2.0 * intersection + self.smooth)
            /
            (probabilities.sum() + targets.sum() + self.smooth)
        )

        return 1.0 - dice_score
    
class CombinedLoss(nn.Module):
    """
    Combined BCE and Dice loss for binary segmentation.
    """

    def __init__(self, alpha=0.5):
        super().__init__()

        self.alpha = alpha
        self.bce = BCELoss()
        self.dice = DiceLoss()

    def forward(self, predictions, targets):

        bce_value = self.bce(predictions, targets)
        dice_value = self.dice(predictions, targets)

        return (
            self.alpha * bce_value
            + (1.0 - self.alpha) * dice_value
        )