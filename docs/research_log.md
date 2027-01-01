# Research Development Log

## Project
Transformer-Based Cardiac Image Segmentation

## Day 0 - Environment Setup

### Completed
- Created GitHub repository.
- Configured Ubuntu through WSL2.
- Installed Python 3.11.
- Created virtual environment using uv.
- Installed PyTorch.
- Installed supporting scientific Python libraries.
- Verified library imports.
- Generated dependency lock file.
- Established initial project structure.

### Hardware
- CPU: Intel Core i5-1145G7
- GPU: Intel Iris Xe Graphics
- Initial computation: CPU

### Next Steps
- Finalize project structure.
- Inspect Kaggle dataset.
- Analyze images, masks and Excel metadata.


## Day 1 — Medical Imaging and Dataset Exploration

### 1. Dataset inventory

The downloaded cardiac catheterization dataset contains:

- 1,717 PNG images.
- 1,717 PNG segmentation masks.
- 1,717 CSV annotation records.
- CSV columns: `image_id` and `annotations`.
- All inspected images and masks have dimensions of 512 × 512 pixels.
- No missing CSV values or unmatched image/mask/CSV identifiers were identified during the initial inventory.

### 2. Image and mask characteristics

- Images are grayscale, stored as 8-bit unsigned integers.
- An inspected image had an intensity range of 19–227.
- PNG masks are predominantly binary, with pixel values 0 and 255.
- 46 of 1,717 masks contain intermediate grayscale values (1–254).
- Intermediate values account for approximately 0.025% of all mask pixels.
- These intermediate values appear consistent with boundary antialiasing or image-processing effects; their exact origin remains unverified.

### 3. CSV Run-Length Encoding investigation

An RLE decoder was implemented using one-based starting positions and column-major (Fortran) array order.

Validation findings:

- The decoder reproduced the PNG mask exactly for the sample `0655[0]_47`.
- It also reproduced 20 consecutive samples from the same filename group.
- It reproduced 20 samples selected from different filename groups.
- However, substantial discrepancies were discovered in the `2C7141[0]` group.

Four frames from that group were investigated:

| Frame | PNG foreground | RLE foreground | IoU |
|---|---:|---:|---:|
| 83 | 46,555 | 79,327 | 0.2400 |
| 100 | 36,018 | 59,312 | 0.1833 |
| 120 | 52,727 | 88,085 | 0.2567 |
| 124 | 46,167 | 79,927 | 0.2292 |

Alternative starting offsets and array reshaping orders did not resolve the discrepancy for frame 120.

**Finding:** The relationship between the CSV annotations and PNG masks is not yet fully established. The CSV annotations must not be assumed to represent the same pixel-level segmentation as the PNG masks.

### 4. Potential filename groups

Filename analysis identified 42 potential groups by removing the final frame-number suffix.

- Smallest group: 3 images.
- Largest group: 97 images.
- Mean group size: approximately 40.88 images.
- Median group size: 39.5 images.

The meaning of these groups has not yet been verified. They must not be treated as confirmed patient or procedure identifiers.

This raises a potential data leakage concern: related frames could be distributed across training and testing sets if individual images are randomly split.

### 5. Current preprocessing decisions

- Preserve all original PNG images and masks.
- Do not overwrite or modify raw data.
- Do not apply a permanent binary threshold before validating mask semantics.
- Use PNG masks as provisional segmentation targets.
- Keep CSV RLE annotations separate until their relationship with PNG masks is clarified.
- Investigate group-aware dataset splitting before model development.

### 6. Outstanding investigations

1. Verify the dataset's original documentation and annotation conventions.
2. Establish what the filename groups represent.
3. Investigate why some CSV RLE annotations disagree with their corresponding PNG masks.
4. Confirm the segmentation target and mask semantics.
5. Design a leakage-resistant train/validation/test split.

**Day 1 status:** Medical imaging fundamentals, segmentation concepts, dataset inventory, image/mask inspection, RLE investigation, and preliminary data-quality assessment completed.


## Day 2 — Image Preprocessing and Dataset Analysis

### 1. Original image characteristics

Investigated the original 512 × 512 grayscale images.

An inspected sample had:
- Data type: uint8.
- Intensity range: 19–227.
- Mean intensity: 113.91.
- Standard deviation: 47.72.
- 166 unique intensity values.

### 2. Intensity normalization

Compared two normalization methods:

**Scale normalization**

I_scaled = I / 255

**Min-max normalization**

I_minmax = (I - I_min) / (I_max - I_min)

For the inspected sample, min-max normalization increased the standard deviation from approximately 0.1871 to 0.2294.

Scale normalization was retained as the initial baseline because it preserves the original relative intensity scaling without independently stretching each image.

No permanent normalization pipeline has been applied to the raw dataset.

### 3. Image resizing and interpolation

Compared resolutions of:
- 512 × 512.
- 256 × 256.
- 128 × 128.

The inspected image retained its general appearance at lower resolutions, although finer spatial details were reduced.

Nearest-neighbor interpolation was used for masks. The foreground percentage remained approximately 23.08% across all three resolutions for the inspected sample.

The original 512 × 512 resolution remains the baseline.

### 4. ROI and cropping investigation

Calculated the foreground bounding box for a sample image:

- Bounding-box dimensions: 348 × 237.
- Exact ROI cropping removed substantial surrounding context.
- A 10% margin was added around the bounding box.
- The padded ROI measured 416 × 283.
- All foreground pixels were preserved.

However, mask-derived cropping requires the ground-truth mask and cannot directly be used during inference.

ROI cropping was not adopted.

### 5. Dataset-wide intensity analysis

All 1,717 images were analyzed.

| Statistic | Minimum | Mean | Median | Maximum |
|---|---:|---:|---:|---:|
| Per-image mean intensity | 65.04 | 106.62 | 104.11 | 156.13 |
| Per-image standard deviation | 29.10 | 43.63 | 42.53 | 61.75 |

All images were verified to have dimensions of 512 × 512.

Visual inspection of statistical outliers showed substantial brightness and intensity variation. Statistical extremes were not automatically classified as corrupted images.

### 6. Dataset-wide mask analysis

All 1,717 masks were analyzed.

Foreground area statistics:

- Mean: 15.46%.
- Standard deviation: 5.18 percentage points.
- Minimum: 3.50%.
- 25th percentile: 11.76%.
- Median: 15.40%.
- 75th percentile: 18.70%.
- Maximum: 32.08%.

A large difference in foreground area exists between some filename groups.

The inspected extreme masks appeared coherent, but their anatomical meaning was not independently verified.

Mask intensity distribution:
- 1,671 masks contain exactly two unique intensity values.
- 46 masks contain more than two unique intensity values.

### 7. Foreground spatial distribution

Calculated normalized foreground centroids and boundary margins for all 1,717 masks.

Mean normalized foreground center:

- X: 0.5466.
- Y: 0.5682.

Median normalized boundary margins:

- Left: 0.2793.
- Right: 0.1738.
- Top: 0.3555.
- Bottom: 0.2461.

The target regions are concentrated in a relatively consistent area but show meaningful spatial variation. Some targets approach image boundaries.

A fixed center crop or single shared bounding box is therefore not justified.

### 8. Provisional preprocessing decisions

| Component | Decision |
|---|---|
| Input dimensions | 512 × 512 |
| Image channels | Grayscale |
| Image dtype | float32 |
| Intensity scaling | Divide by 255 |
| Image interpolation | Bilinear if resizing |
| Mask interpolation | Nearest neighbor |
| ROI cropping | Not adopted |
| Segmentation targets | Original PNG masks |
| Raw dataset | Preserve unchanged |

### 9. Outstanding investigations

1. Verify the semantics of the 46 masks with intermediate intensity values.
2. Establish the meaning of filename-derived groups.
3. Investigate the CSV RLE and PNG mask discrepancies.
4. Design a leakage-resistant dataset split.
5. Evaluate normalization and preprocessing choices during model experiments.

**Day 2 status:** Image preprocessing fundamentals, normalization, resizing, interpolation, ROI analysis, dataset-wide intensity analysis, foreground-area analysis, and spatial distribution analysis completed.

# Day 3 — Segmentation Methodology and PyTorch Fundamentals

## 1. Objectives

The objective of Day 3 was to understand the theoretical and practical foundations of image segmentation, particularly the concepts required to develop a transformer-based cardiac image segmentation model.

## 2. Topics Studied

### 2.1 Semantic Segmentation
- Understood semantic segmentation and its distinction from image classification and object detection.
- Studied input images, ground-truth masks, probability maps, and predicted segmentation masks.
- Reviewed binary segmentation for foreground and background regions.

### 2.2 U-Net Architecture
- Studied the encoder, bottleneck, and decoder.
- Understood convolutional layers, learnable kernels, feature maps, and max pooling.
- Studied upsampling and skip connections.
- Reviewed the role of the final 1×1 convolution and sigmoid activation in binary segmentation.

### 2.3 CNNs and Transformers
- Compared convolutional neural networks and Transformer architectures.
- Studied image patching and tokenization.
- Calculated token counts for different patch sizes using a 512 × 512 image.
- Reviewed the advantages and computational considerations of self-attention.

### 2.4 Self-Attention and Transformer Encoder
- Studied Query, Key, and Value projections.
- Reviewed scaled dot-product attention:

  Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V

- Studied multi-head attention, positional embeddings, residual connections, Layer Normalization, and feed-forward networks.
- Reviewed the Transformer encoder structure.

### 2.5 Transformer-Based Segmentation Architectures
Reviewed:
- Vision Transformer (ViT)
- TransUNet
- UNETR
- Swin-UNet

No final architecture was selected. Architecture selection will follow dataset validation and experimental planning.

### 2.6 Dataset Splitting and Data Leakage
- Studied training, validation, and test datasets.
- Investigated potential filename-based image groups.
- Identified 42 potential groups among 1,717 images.
- Established that filename prefixes cannot yet be confirmed as patient or procedure identifiers.
- Identified the risk of data leakage if correlated frames are distributed across different subsets.

### 2.7 Segmentation Evaluation Metrics
Studied:
- True Positive, False Positive, False Negative, and True Negative.
- Dice Score.
- Intersection over Union (IoU).
- Precision, Recall, and F1 Score.
- Hausdorff Distance (HD) and HD95.

Dice and IoU measure segmentation overlap, while Hausdorff metrics measure boundary displacement.

### 2.8 Segmentation Loss Functions
Studied:
- Binary Cross-Entropy (BCE) Loss.
- Soft Dice Loss.
- Combined BCE and Dice Loss.

Reviewed the distinction between evaluation metrics and differentiable training objectives.

### 2.9 PyTorch Dataset and DataLoader
Implemented a basic PyTorch Dataset to load corresponding cardiac images and masks.

Verified:
- Total image samples: 1,717.
- Image tensor shape: [1, 512, 512].
- Mask tensor shape: [1, 512, 512].
- Image and mask data types: float32.
- Image normalization: division by 255.
- Batch size: 4.
- Batch image shape: [4, 1, 512, 512].
- Batch mask shape: [4, 1, 512, 512].

The data-loading experiment completed successfully.

## 3. Practical Work

Notebook created:

`notebooks/03_segmentation_methodology.ipynb`

Practical exercises covered:
- NumPy experiments for feature-map concatenation.
- Image patch and token calculations.
- Toy self-attention calculations.
- Evaluation metric calculations.
- Hausdorff Distance implementation.
- PyTorch Dataset and DataLoader implementation.

# Day 4 — Dataset Validation, Experimental Design and Preprocessing

## 1. Dataset Integrity

Validated correspondence between the image, mask, and CSV annotation identifiers.

- Images: 1,717
- PNG masks: 1,717
- CSV annotation IDs: 1,717
- Missing or unmatched identifiers: 0

All samples have corresponding image, mask, and CSV entries.

## 2. Intermediate Mask Intensities

Investigated the 46 masks containing pixel intensities between 1 and 254.

- 1,671 masks contain only 0 and 255.
- 46 masks contain intermediate values.
- Intermediate pixels are concentrated near mask boundaries.
- Across the 46 affected masks, approximately 93.18% of intermediate pixels were within 3 pixels of the binary boundary.

The spatial distribution is consistent with boundary smoothing or antialiasing, although the exact origin remains unverified.

## 3. PNG Masks and CSV RLE Discrepancy

Investigated the relationship between PNG masks and CSV RLE annotations.

Multiple decoding conventions were tested. The tested RLE decoding did not reproduce the corresponding PNG mask. A cross-dataset comparison also failed to identify a convincing match.

Both annotation sources remain preserved. PNG masks are selected as the provisional primary annotation source for initial experiments. The CSV discrepancy remains unresolved.

## 4. Filename Groups and Potential Data Leakage

Identified 42 potential groups using the filename prefix before the final frame-number component.

- Total images: 1,717
- Potential groups: 42
- Largest group: 97 images
- Smallest groups: 3 images
- Groups with consecutive frame numbers: 33
- Groups with missing frame numbers: 9

These groups are treated as provisional sequence identifiers. Their patient/procedure-level meaning has not been verified.

## 5. Group-aware Dataset Split

Evaluated 1,000 candidate group-aware splits and selected random seed 464.

| Subset | Images | Percentage | Groups |
|---|---:|---:|---:|
| Training | 1,203 | 70.06% | 28 |
| Validation | 255 | 14.85% | 7 |
| Testing | 259 | 15.08% | 7 |

No group overlaps between the three subsets.

The split manifest was saved as `data/processed/split_manifest.csv`. It contains 1,717 unique image identifiers.

The test set is reserved for final evaluation.

## 6. Mask Threshold and Topology Investigation

Compared binary conversion thresholds 1, 127, and 254.

Among the 46 masks containing intermediate intensities:

- Threshold 1 produced multiple connected components in 34 masks.
- Threshold 127 produced exactly one connected component in all 46 masks.
- Threshold 254 produced multiple connected components in all 46 masks.

The remaining 1,671 masks were already binary. Of these, 88 contained multiple connected components.

Visual inspection and component-size analysis showed that most secondary components were small. No connected-component filtering or morphological operations were adopted.

Threshold 127 was selected as a provisional binary-mask conversion policy. Original PNG masks remain unchanged.

## 7. Final Preprocessing Design

The preprocessing pipeline uses:

- Input image: grayscale PNG, 512 × 512.
- Image dtype: float32.
- Image normalization: division by 255.
- Mask source: original PNG mask.
- Mask threshold: 127.
- Binary mask values: 0 and 1.
- Output image and mask shape: 1 × 512 × 512.
- No resizing or cropping.
- No morphological operations.

## 8. Full Dataset Validation

Tested the preprocessing implementation on all 1,717 samples.

All six validation checks passed:

- Image dimensions.
- Mask dimensions.
- Image dtype.
- Mask dtype.
- Image intensity range.
- Binary mask values.

Result: 1,717 / 1,717 samples passed all checks.

## 9. Remaining Limitations

1. The relationship between PNG masks and CSV RLE annotations remains unresolved.
2. The exact origin of intermediate mask intensities is unverified.
3. Filename groups have not been confirmed as patient- or procedure-level identifiers.
4. Threshold 127 is provisional and requires further validation against annotation evidence.

## 10. Next Steps

- Finalize reusable preprocessing code.
- Build a PyTorch Dataset using the saved split manifest.
- Validate DataLoader behavior for all three subsets.
- Establish a baseline segmentation model.
- Begin controlled model experiments with reproducible configurations.

## Day 5 — PyTorch Dataset and DataLoader

### Objective
Implement a reusable PyTorch Dataset and DataLoaders for loading cardiac X-ray images and their corresponding segmentation masks.

### Implementation
- Created `src/cardiac_segmentation/data/dataset.py`.
- Implemented `CardiacSegmentationDataset` using PyTorch's `Dataset` class.
- Loaded image-mask pairs using the Day 4 preprocessing function.
- Converted NumPy arrays into PyTorch tensors.
- Created separate training, validation, and test datasets.
- Created DataLoaders with batch size 4.

### Dataset Split
| Split | Samples |
|---|---:|
| Training | 1,203 |
| Validation | 255 |
| Test | 259 |
| Total | 1,717 |

### DataLoader Results
| Split | Batches |
|---|---:|
| Training | 301 |
| Validation | 64 |
| Test | 65 |

### Validation
- Image batch shape: `(4, 1, 512, 512)`.
- Mask batch shape: `(4, 1, 512, 512)`.
- Image and mask dtype: `float32`.
- Image values normalized to `[0, 1]`.
- Mask values are binary `{0, 1}`.
- Visually inspected four image-mask pairs.
- Confirmed that the Dataset and DataLoader pipeline works correctly.

### Outcome
The PyTorch data-loading pipeline is implemented and validated. The data is ready to be supplied to a cardiac image segmentation model.

### Next Steps
Begin segmentation model implementation and establish a baseline architecture.

### Day 6 — U-Net Architecture Implementation and Validation

**Objective:** Implement and validate a U-Net architecture for binary cardiac image segmentation.

**Implementation:**
- Implemented DoubleConv blocks using two 3×3 convolution layers with ReLU activations.
- Implemented the encoder with four feature-extraction stages.
- Implemented the bottleneck with 1,024 feature channels.
- Implemented decoder blocks using transposed convolutions and skip connections.
- Implemented a final 1×1 convolution producing one output channel.
- Integrated all components into the complete UNet model.

**Architecture specifications:**
- Input channels: 1
- Output channels: 1
- Input resolution: 512×512
- Total parameters: 31,030,593
- Trainable parameters: 31,030,593
- Output: single-channel logits.

**Validation results:**
- Successfully tested forward passes at 128×128, 256×256 and 512×512.
- Verified that output spatial dimensions match input dimensions.
- Successfully tested a real training sample through the Dataset, DataLoader and U-Net.
- Confirmed input, mask and output tensors have shape (1, 1, 512, 512).
- Confirmed tensors use float32.
- Applied sigmoid to convert logits into probabilities.
- Visualized the original X-ray, ground-truth mask and untrained model probabilities.

**Initial prediction observation:**
The untrained model produced probabilities close to 0.5, with a minimum of 0.5037, maximum of 0.5059 and mean of 0.5048. This is expected before training and does not indicate segmentation performance.

**Hardware environment:**
- CPU execution.
- CUDA unavailable.
- System RAM: approximately 7.6 GB.
- Full-resolution single-sample inference completed successfully.

**Limitations:**
The architecture has been validated structurally and computationally, but segmentation accuracy has not yet been evaluated. Model training and quantitative evaluation remain future tasks.

**Outcome:** U-Net implementation and initial validation completed.


## Day 7 — Loss Functions and Evaluation Metrics

**Status:** Completed

### Work completed
- Implemented Binary Cross-Entropy loss using `BCEWithLogitsLoss`.
- Implemented Soft Dice Loss.
- Implemented Combined BCE + Dice Loss.
- Implemented Dice coefficient.
- Implemented Intersection over Union (IoU).
- Tested all implementations using synthetic examples.
- Verified perfect segmentation metrics.
- Integrated the losses and metrics with the U-Net and a real cardiac X-ray sample.
- Visualized the original image, ground-truth mask, probability map, and predicted mask.

### Validation results
- Synthetic loss and metric tests passed.
- Perfect segmentation: Dice = 1.0, IoU = 1.0.
- Real image integration: input, target, and prediction shapes were all `(1, 1, 512, 512)`.
- All calculations completed successfully on CPU.

### Observations
The U-Net remains untrained. Near-zero Dice and IoU scores on the real sample are expected and are not indicators of final model performance.

### Files created
- `src/cardiac_segmentation/losses/segmentation_losses.py`
- `src/cardiac_segmentation/evaluation/segmentation_metrics.py`
- `notebooks/07_loss_functions_and_metrics.ipynb`

### Conclusion
Loss functions and evaluation metrics were successfully implemented, tested, and integrated with the U-Net architecture and real dataset.

### Day 8 — U-Net Training Pipeline
- Implemented Trainer class.
- Implemented training and validation methods.
- Implemented checkpoint saving.
- Configured Adam optimizer and Combined BCE-Dice loss.
- Verified forward pass, backward pass, and optimizer update.
- Successfully tested training and validation on two resized samples.
- Verified checkpoint saving and loading.
- Verified complete fit() execution.
- Full-scale training remains pending due to CPU computational limitations.

### Metric	Epoch 1
Training loss	0.2469
Validation loss	0.1612
Validation Dice	0.8315
Validation IoU	0.7173
Runtime	70.35 min

### Epochs completed: 2
- Best validation Dice: 0.8832
- Best validation IoU: 0.7957
- Best validation loss: 0.1210

## Day 10 — U-Net Baseline Training

### Experimental Configuration
- Architecture: U-Net
- Input resolution: 256 × 256
- Batch size: 1
- Optimizer: Adam
- Learning rate: 0.0001
- Loss: Combined BCE and Dice Loss
- Device: CPU
- Training samples: 1,203
- Validation samples: 255

### Training Results

| Epoch | Training Loss | Validation Loss | Dice | IoU | Runtime (min) |
|------:|--------------:|----------------:|-----:|----:|--------------:|
| 1 | 0.2469 | 0.1612 | 0.8315 | 0.7173 | 70.35 |
| 2 | 0.1032 | 0.1210 | 0.8832 | 0.7957 | 48.35 |
| 3 | 0.0768 | 0.1261 | 0.8764 | 0.7878 | 125.06 |

### Observations
- Training loss decreased across all three epochs.
- Epoch 2 achieved the best validation loss, Dice and IoU.
- Epoch 3 showed a slight decline in validation performance.
- This may indicate early overfitting.
- Epoch 2 is selected as the best U-Net epoch based on validation performance.

### Conclusion
The U-Net baseline training pipeline was successfully executed.
Epoch 2 represents the best observed validation performance.
The held-out test set remains unused.


## Day 11 — Transformer U-Net Training

### 1. Objective

Train the implemented Transformer U-Net architecture using the established experimental configuration and compare its validation performance with the U-Net baseline.

### 2. Experimental Configuration

- **Architecture:** Transformer U-Net
- **Input channels:** 1 (grayscale)
- **Output channels:** 1 (binary segmentation)
- **Input resolution:** 256 × 256
- **Batch size:** 1
- **Training samples:** 1,203
- **Validation samples:** 255
- **Training/validation split:** Existing group-aware dataset split
- **Optimizer:** Adam
- **Learning rate:** 0.0001
- **Loss function:** Combined BCE and Dice Loss
- **Loss weighting:** α = 0.5
- **Device:** CPU
- **Random seed:** 464
- **Number of epochs:** 3

### 3. Training Results

| Epoch | Training Loss | Validation Loss | Validation Dice | Validation IoU | Runtime (minutes) |
|------:|--------------:|----------------:|----------------:|---------------:|------------------:|
| 1 | 0.2669 | 0.1369 | 0.8637 | 0.7663 | 29.92 |
| 2 | 0.0926 | 0.1341 | 0.8689 | 0.7754 | 16.99 |
| 3 | 0.0712 | 0.1113 | 0.8916 | 0.8085 | 12.23 |

### 4. Observations

- Training loss decreased consistently across all three epochs.
- Validation loss decreased from 0.1369 in Epoch 1 to 0.1113 in Epoch 3.
- Validation Dice increased from 0.8637 to 0.8916.
- Validation IoU increased from 0.7663 to 0.8085.
- Epoch 3 achieved the best validation loss, Dice coefficient, and IoU.
- Training runtime decreased across successive epochs.
- The Transformer U-Net demonstrated promising validation performance with a substantially smaller parameter count than the conventional U-Net.
- The observed results are based on the validation dataset and do not yet establish generalization performance on the held-out test set.

### 5. Best Model Selection

Epoch 3 was selected as the best Transformer U-Net model based on its lowest validation loss and highest validation Dice and IoU values.

The best model checkpoint is stored at:

`checkpoints/transformer_unet_best.pth`

### 6. Comparison with U-Net Baseline

The best validation results obtained from each architecture are summarized below.

| Metric | U-Net (Epoch 2) | Transformer U-Net (Epoch 3) |
|---|---:|---:|
| Training Loss | 0.1032 | 0.0712 |
| Validation Loss | 0.1210 | 0.1113 |
| Validation Dice | 0.8832 | 0.8916 |
| Validation IoU | 0.7957 | 0.8085 |
| Parameters | 31,030,593 | 1,681,489 |

The Transformer U-Net achieved a higher validation Dice coefficient and IoU, together with a lower validation loss. It also contains substantially fewer trainable parameters.

These findings are preliminary and require confirmation through evaluation on the untouched test set.

### 7. Conclusion

The Transformer U-Net training pipeline was successfully executed for three epochs. Validation performance improved consistently throughout training, with Epoch 3 producing the best observed results.

The training experiment is complete. Both architectures are now prepared for final evaluation using their respective best validation checkpoints.

The held-out test dataset remains unused and reserved for the final comparative evaluation.