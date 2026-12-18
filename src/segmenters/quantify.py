"""NIfTI voxel-to-mL quantification, Dice scoring, and headless peak-slice overlays."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.segmenters.base import (
    ModalityShapeMismatchError,
    SegmentationMasks,
    TumorVolumesML,
)

CONTOUR_COLORS: dict[str, str] = {
    "WT": "#00FF7F",
    "TC": "#FF3B30",
    "ET": "#FFD60A",
}


def read_nifti_geometry(nifti_path: Path) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Read 3D volume shape and voxel spacing (mm) from a NIfTI header."""
    img = nib.load(str(nifti_path))
    shape = img.shape
    if len(shape) < 3:
        raise ValueError(f"Expected 3D NIfTI volume at {nifti_path}, got shape {shape}")
    zooms = img.header.get_zooms()
    if len(zooms) < 3:
        raise ValueError(f"Expected at least 3 NIfTI zooms at {nifti_path}, got {zooms}")

    volume_shape = (int(shape[0]), int(shape[1]), int(shape[2]))
    voxel_spacing_mm = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return volume_shape, voxel_spacing_mm


def validate_modality_geometries(
    modality_paths: dict[str, Path],
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Ensure all four MRI modalities have identical 3D shapes and return canonical geometry."""
    shapes: dict[str, tuple[int, int, int]] = {}
    spacings: dict[str, tuple[float, float, float]] = {}

    for modality, path in modality_paths.items():
        shape, spacing = read_nifti_geometry(path)
        shapes[modality] = shape
        spacings[modality] = spacing

    unique_shapes = set(shapes.values())
    if len(unique_shapes) != 1:
        raise ModalityShapeMismatchError(f"Modalities have mismatched 3D shapes: {shapes}")

    ref_key = "t1c" if "t1c" in shapes else next(iter(shapes))
    return shapes[ref_key], spacings[ref_key]


def compute_volumes_ml(
    wt: np.ndarray,
    tc: np.ndarray,
    et: np.ndarray,
    voxel_spacing_mm: tuple[float, float, float],
) -> TumorVolumesML:
    """Convert binary 3D subregion masks into physical volumes in mL (cm^3)."""
    wt_bool = np.asarray(wt, dtype=bool)
    tc_bool = np.asarray(tc, dtype=bool)
    et_bool = np.asarray(et, dtype=bool)

    if not (wt_bool.shape == tc_bool.shape == et_bool.shape):
        raise ValueError(
            f"Mask shapes must match: wt={wt_bool.shape}, tc={tc_bool.shape}, et={et_bool.shape}"
        )
    if wt_bool.ndim != 3:
        raise ValueError(f"Expected 3D binary masks, got ndim={wt_bool.ndim}")

    dx, dy, dz = voxel_spacing_mm
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"Voxel spacing dimensions must be positive, got {voxel_spacing_mm}")

    voxel_ml = (float(dx) * float(dy) * float(dz)) / 1000.0
    wt_ml = float(np.count_nonzero(wt_bool)) * voxel_ml
    tc_ml = float(np.count_nonzero(tc_bool)) * voxel_ml
    et_ml = float(np.count_nonzero(et_bool)) * voxel_ml
    ed_ml = max(0.0, wt_ml - tc_ml)

    return TumorVolumesML(
        WT=round(wt_ml, 6),
        TC=round(tc_ml, 6),
        ET=round(et_ml, 6),
        ED=round(ed_ml, 6),
    )


def compute_enhancing_to_wt_ratio(volumes_ml: TumorVolumesML) -> float:
    """Return V_ET / V_WT safely guarded against division by zero when V_WT == 0."""
    if volumes_ml.WT <= 0.0:
        return 0.0
    return round(volumes_ml.ET / volumes_ml.WT, 6)


def find_peak_axial_slice(wt_mask: np.ndarray) -> int:
    """Return the axial z-index with maximum 2D Whole Tumor area (or D // 2 if empty)."""
    wt_bool = np.asarray(wt_mask, dtype=bool)
    if wt_bool.ndim != 3:
        raise ValueError(f"Expected 3D WT mask, got shape {wt_bool.shape}")

    area_per_slice = wt_bool.sum(axis=(0, 1))
    if int(area_per_slice.max()) == 0:
        return int(wt_bool.shape[2] // 2)
    return int(np.argmax(area_per_slice))


def compute_region_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute 3D Dice Similarity Coefficient; returns 1.0 when both masks are empty."""
    pred_bool = np.asarray(pred, dtype=bool)
    gt_bool = np.asarray(gt, dtype=bool)
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(
            f"Prediction and ground-truth shapes must match: {pred_bool.shape} vs {gt_bool.shape}"
        )

    pred_sum = int(np.count_nonzero(pred_bool))
    gt_sum = int(np.count_nonzero(gt_bool))
    if pred_sum + gt_sum == 0:
        return 1.0
    intersection = int(np.count_nonzero(pred_bool & gt_bool))
    return (2.0 * intersection) / (pred_sum + gt_sum)


def _normalize_slice_for_display(slice_2d: np.ndarray) -> np.ndarray:
    """Robustly contrast-stretch a 2D MRI slice to [0, 1] using nonzero percentiles."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    nonzero = arr[arr > 0]
    if nonzero.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(nonzero, [1.0, 99.0])
    if hi <= lo:
        hi = float(nonzero.max())
        lo = float(nonzero.min())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def render_peak_slice_overlay(
    t1c_volume: np.ndarray,
    t2f_volume: np.ndarray,
    masks: SegmentationMasks,
    peak_axial_slice: int,
    case_id: str,
    backend: str,
    output_path: Path,
) -> Path:
    """Render a headless 2-panel (T1Gd + FLAIR) peak-slice PNG with WT/TC/ET contours."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t1c_2d = _normalize_slice_for_display(t1c_volume[:, :, peak_axial_slice])
    t2f_2d = _normalize_slice_for_display(t2f_volume[:, :, peak_axial_slice])
    wt_2d = np.asarray(masks.wt[:, :, peak_axial_slice], dtype=np.float32)
    tc_2d = np.asarray(masks.tc[:, :, peak_axial_slice], dtype=np.float32)
    et_2d = np.asarray(masks.et[:, :, peak_axial_slice], dtype=np.float32)

    fig = Figure(figsize=(10, 5), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    panels = [
        (axes[0], t1c_2d, "T1Gd (t1c)"),
        (axes[1], t2f_2d, "FLAIR (t2f)"),
    ]
    contours = [
        ("WT", wt_2d, 1.4),
        ("TC", tc_2d, 1.3),
        ("ET", et_2d, 1.2),
    ]

    for ax, img_2d, title in panels:
        ax.imshow(img_2d, cmap="gray")
        for region_name, region_2d, lw in contours:
            if np.any(region_2d > 0.5) and np.any(region_2d < 0.5):
                ax.contour(
                    region_2d,
                    levels=[0.5],
                    colors=[CONTOUR_COLORS[region_name]],
                    linewidths=lw,
                )
        ax.set_title(title)
        ax.axis("off")

    legend_handles = [
        Line2D([0], [0], color=CONTOUR_COLORS["WT"], lw=2, label="WT (Whole Tumor)"),
        Line2D([0], [0], color=CONTOUR_COLORS["TC"], lw=2, label="TC (Tumor Core)"),
        Line2D([0], [0], color=CONTOUR_COLORS["ET"], lw=2, label="ET (Enhancing Tumor)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{case_id} ({backend}) — Peak Axial Slice z={peak_axial_slice}")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path
