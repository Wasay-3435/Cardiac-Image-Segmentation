
import torch

from cardiac_segmentation.evaluation.segmentation_metrics import (
    dice_coefficient,
    intersection_over_union
)


class Trainer:
    """
    Handles model training and validation for binary cardiac segmentation.
    """

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device,
        train_loader,
        val_loader,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.model.to(self.device)

    def train_one_epoch(self):
        """Train the model for one complete epoch."""

        self.model.train()
        running_loss = 0.0

        for images, masks in self.train_loader:

            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            predictions = self.model(images)
            loss = self.criterion(predictions, masks)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        return running_loss / len(self.train_loader)

    def validate_one_epoch(self):
        """Evaluate the model on the validation dataset."""

        self.model.eval()

        running_loss = 0.0
        running_dice = 0.0
        running_iou = 0.0

        with torch.inference_mode():

            for images, masks in self.val_loader:

                images = images.to(self.device)
                masks = masks.to(self.device)

                predictions = self.model(images)
                loss = self.criterion(predictions, masks)

                dice = dice_coefficient(predictions, masks)
                iou = intersection_over_union(predictions, masks)

                running_loss += loss.item()
                running_dice += dice.item()
                running_iou += iou.item()

        num_batches = len(self.val_loader)

        return (
            running_loss / num_batches,
            running_dice / num_batches,
            running_iou / num_batches
        )

    def save_checkpoint(self, filepath, epoch, best_val_loss):
        """Save the model and optimizer state."""

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": best_val_loss,
        }

        torch.save(checkpoint, filepath)

        print(f"Checkpoint saved: {filepath}")

    def fit(self, epochs, checkpoint_path):
        """Run the complete training and validation process."""

        best_val_loss = float("inf")

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_dice": [],
            "val_iou": [],
        }

        for epoch in range(epochs):

            print(f"\nEpoch [{epoch + 1}/{epochs}]")

            train_loss = self.train_one_epoch()

            val_loss, val_dice, val_iou = (
                self.validate_one_epoch()
            )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_dice"].append(val_dice)
            history["val_iou"].append(val_iou)

            print(f"Training Loss:   {train_loss:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Dice: {val_dice:.4f}")
            print(f"Validation IoU:  {val_iou:.4f}")

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                self.save_checkpoint(
                    filepath=checkpoint_path,
                    epoch=epoch + 1,
                    best_val_loss=best_val_loss,
                )

        return history
