"""Run sliding-window inference on one validation case and save a PNG of predicted masks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from monai.data import Dataset
from monai.inferers import sliding_window_inference

from data_loader import SEG_LABELS
from dataset import (
    DATA_ROOT,
    LABEL_KEY,
    PATCH_SIZE,
    build_data_list,
    get_val_transforms,
    split_holdout_data_list,
)
from inference import (
    CHECKPOINT,
    HOLDOUT_SEED,
    PROB_THRESHOLD,
    SW_BATCH_SIZE,
    SW_OVERLAP,
    VAL_FRACTION,
)
from model import build_model

FLAIR_CHANNEL = 3  # image channels: t1n, t1c, t2w, t2f
OUTPUT_DIR = Path("results")


def pred_binary_to_label_map(pred_binary: torch.Tensor) -> np.ndarray:
    """Map [3, H, W, D] binary channels (NCR, ED, ET) to a single label volume.

    Overlaps resolve as ET > NCR > ED for display.
    """
    ncr = pred_binary[0].bool().cpu().numpy()
    ed = pred_binary[1].bool().cpu().numpy()
    et = pred_binary[2].bool().cpu().numpy()

    label_map = np.zeros(ncr.shape, dtype=np.uint8)
    label_map[ed] = 2
    label_map[ncr] = 1
    label_map[et] = 3
    return label_map


def best_axial_slice(label_map: np.ndarray) -> int:
    tumor_per_slice = (label_map > 0).sum(axis=(0, 1))
    return int(np.argmax(tumor_per_slice))


def save_prediction_figure(
    flair_slice: np.ndarray,
    pred_slice: np.ndarray,
    gt_slice: np.ndarray,
    patient_id: str,
    depth_idx: int,
    out_path: Path,
) -> None:
    seg_colors = ["black", "red", "green", "yellow"]
    seg_cmap = ListedColormap(seg_colors)
    seg_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], seg_cmap.N)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(flair_slice, cmap="gray")
    axes[0].set_title("FLAIR")

    im_pred = axes[1].imshow(
        pred_slice, cmap=seg_cmap, norm=seg_norm, interpolation="nearest"
    )
    axes[1].set_title("Predicted")
    cbar = fig.colorbar(im_pred, ax=axes[1], ticks=[0, 1, 2, 3], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels([SEG_LABELS[i] for i in range(4)])

    axes[2].imshow(gt_slice, cmap=seg_cmap, norm=seg_norm, interpolation="nearest")
    axes[2].set_title("Ground truth")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{patient_id} — axial slice {depth_idx}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    data_list = build_data_list(DATA_ROOT)
    _, val_list = split_holdout_data_list(
        data_list, val_fraction=VAL_FRACTION, seed=HOLDOUT_SEED
    )
    entry = val_list[0]
    patient_id = Path(entry[LABEL_KEY]).parent.name
    print(f"Visualizing validation case: {patient_id}")

    sample = Dataset(data=[entry], transform=get_val_transforms())[0]
    image = sample["image"].unsqueeze(0).to(device)
    label = sample[LABEL_KEY]

    model = build_model().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=image,
            roi_size=PATCH_SIZE,
            sw_batch_size=SW_BATCH_SIZE,
            predictor=model,
            overlap=SW_OVERLAP,
        )
        pred_binary = torch.sigmoid(logits)[0] > PROB_THRESHOLD

    pred_map = pred_binary_to_label_map(pred_binary)
    gt_map = label.squeeze(0).cpu().numpy().astype(np.uint8)
    flair = image[0, FLAIR_CHANNEL].cpu().numpy()

    depth_idx = best_axial_slice(pred_map)
    out_path = OUTPUT_DIR / f"predicted_masks_{patient_id}.png"

    save_prediction_figure(
        flair_slice=flair[:, :, depth_idx],
        pred_slice=pred_map[:, :, depth_idx],
        gt_slice=gt_map[:, :, depth_idx],
        patient_id=patient_id,
        depth_idx=depth_idx,
        out_path=out_path,
    )
    print(f"Saved predicted masks to {out_path}")


if __name__ == "__main__":
    main()
