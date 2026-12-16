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