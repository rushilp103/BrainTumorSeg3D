# BrainTumorSeg3D

Train a 3D U-Net (or utilize the nnU-Net framework) to segment multi-modal brain tumors—using the public BraTS dataset—into distinct sub-regions: edema, enhancing core, and non-enhancing core.

## Tech Stack

| Tool | Role |
|------|------|
| **PyTorch** | Deep learning framework |
| **MONAI** | Medical Open Network for AI — transforms, networks, inference |
| **nnU-Net** | Self-configuring segmentation framework (alternative path) |
| **NiBabel** | Read/write NIfTI volumetric MRI data |
| **Weights & Biases** | Experiment tracking and hyperparameter monitoring |

## Resume Objectives

- Implemented a 3D U-Net pipeline using MONAI to segment multi-modal MRI brain tumors, achieving a mean Dice score of **>0.85** across sub-regions.
- Optimized a preprocessing pipeline utilizing NiBabel for Z-score normalization, random intensity shifts, and 3D spatial cropping to handle volumetric data constraints.
- Monitored hyperparameter tuning and model convergence using Weights & Biases, reducing training time by implementing mixed-precision training.

---

## Phase 1: Data Acquisition & Exploration

### Modalities

| Modality | Description |
|----------|-------------|
| **T1** | Native T1-weighted MRI |
| **T1Gd** | Contrast-enhanced T1 (T1 with gadolinium) |
| **T2** | T2-weighted MRI |
| **FLAIR** | Fluid-attenuated inversion recovery |

### Labels

| Label | Region |
|-------|--------|
| **ED** | Edema |
| **ET** | Enhancing Tumor |
| **NCR** | Non-Enhancing Core / Necrosis |

### Format

Data is stored as **NIfTI** (`.nii.gz`) files, which preserve 3D voxel arrays along with affine transformations for spatial alignment.

### Goal

Successfully download the BraTS dataset, load NIfTI files using NiBabel, and visualize all four MRI modalities alongside ground-truth segmentation masks in 3D slices.

---

## Phase 2: Preprocessing & the MONAI Pipeline

| Step | Description |
|------|-------------|
| **Load & Stack** | Read NIfTI files with NiBabel and stack the four modalities into a single 4-channel 3D tensor `(4 × H × W × D)`. |
| **Crop to Non-Zero** | MRI scans contain large empty regions. Use MONAI transforms to crop strictly to the brain, reducing wasted computation. |
| **Z-Score Normalization** | Intensity varies across scanners. Normalize non-zero brain voxels per modality independently to mean 0 and standard deviation 1. |
| **Spatial Cropping** | Extract fixed-size 3D patches (e.g., `128 × 128 × 128`) from the full volume. |
| **Augmentation** | Apply MONAI transforms such as random spatial flipping and random intensity shifts for robustness. |

### Goal

Build a robust, memory-efficient PyTorch `DataLoader` that outputs normalized, augmented `128 × 128 × 128` multi-channel 3D patches ready for the network.

---

## Phase 3: Model Architecture Setup

| Component | Configuration |
|-----------|---------------|
| **Network** | `monai.networks.nets.UNet` |
| **Input channels** | 4 (MRI modalities) |
| **Output channels** | 3 (tumor sub-regions) |
| **Loss** | `DiceCELoss` — combined Dice Loss + Cross Entropy Loss to handle heavy class imbalance (background vs. tumor) and learn accurate boundaries |

### Goal

Initialize a 3D U-Net that accepts 4-channel input tensors and outputs 3-channel probability maps, coupled with a loss function optimized for high class imbalance.

---

## Phase 4: Training Engine & Optimization

| Technique | Purpose |
|-----------|---------|
| **Weights & Biases** | `wandb.init()` to track learning rate, batch size, loss curves, and epoch durations |
| **Automatic Mixed Precision (AMP)** | `torch.cuda.amp.autocast` and `GradScaler` — cast operations to FP16 instead of FP32 to speed training and cut VRAM usage (~50%) without sacrificing accuracy |
| **Training loop** | Forward pass on 3D patches → `DiceCELoss` → backprop → optimizer step (typically AdamW) |

### Goal

Run a stable training loop monitored via the W&B dashboard, using mixed-precision training to maximize batch size and minimize training time.

---

## Phase 5: Inference & Evaluation

| Step | Description |
|------|-------------|
| **Sliding window inference** | MONAI `sliding_window_inference` — run small patches through the model and stitch predictions into a full brain volume |
| **Evaluation metric** | Dice Similarity Coefficient (DSC) for **Whole Tumor (WT)**, **Tumor Core (TC)**, and **Enhancing Tumor (ET)** |
| **Post-processing** | Threshold output probabilities (e.g., `> 0.5`) to produce final binary masks |

### Goal

Achieve a mean Dice score of **>0.85** across Whole Tumor, Tumor Core, and Enhancing Tumor on unseen validation data.

---

## Target Metrics

| Region | Abbreviation |
|--------|--------------|
| Whole Tumor | WT |
| Tumor Core | TC |
| Enhancing Tumor | ET |

**Success criterion:** mean DSC **> 0.85** across WT, TC, and ET on the validation set.
