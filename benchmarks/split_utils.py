"""Shared seed=42 270-case split, 25-case subset loader, GT helpers, and schemas."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.segmenters.base import SegmentationMasks, resolve_case_modalities

DEFAULT_DATA_ROOT = Path("data/training_data1_v2")
DEFAULT_VAL_FRACTION = 0.2
DEFAULT_HOLDOUT_SEED = 42
DEFAULT_HARDWARE_SUBSET_SIZE = 25


class BenchmarkError(Exception):
    """Base exception for Layer 2 offline benchmarking utilities."""


class SplitConfigError(BenchmarkError, ValueError):
    """Raised when split parameters or dataset root configuration are invalid."""


class InsufficientCasesError(BenchmarkError, ValueError):
    """Raised when a dataset does not have enough cases for the requested split/subset."""


class GroundTruthNotFoundError(BenchmarkError, FileNotFoundError):
    """Raised when a BraTS ground-truth segmentation mask ({case_id}-seg.nii.gz) is missing."""


class VLMEndpointError(BenchmarkError, RuntimeError):
    """Raised when the local OpenAI/llama.cpp VLM server probe fails or is misconfigured."""


class BenchmarkArtifactError(BenchmarkError, FileNotFoundError):
    """Raised when benchmark CSV/JSON report artifacts are missing, empty, or invalid."""


class CaseRecord(BaseModel):
    """Validated metadata pointer to a single BraTS patient directory."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    case_dir: Path
    seg_path: Optional[Path] = None


class MetricStats(BaseModel):
    """Summary distribution statistics (mean, population std, median)."""

    model_config = ConfigDict(frozen=True)

    mean: float = Field(allow_inf_nan=False)
    std: float = Field(ge=0.0, allow_inf_nan=False)
    median: float = Field(allow_inf_nan=False)


def summarize_metric(values: Sequence[float]) -> MetricStats:
    """Compute mean, population std, and median over a non-empty sequence of finite numbers."""
    if not values:
        raise ValueError("Cannot summarize an empty sequence of metric values.")

    floats = [float(v) for v in values]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError(f"Metric values must all be finite, got {floats}")

    arr = np.asarray(floats, dtype=np.float64)
    return MetricStats(
        mean=round(float(np.mean(arr)), 6),
        std=round(float(np.std(arr, ddof=0)), 6),
        median=round(float(np.median(arr)), 6),
    )


def discover_brats_cases(
    data_root: Path = DEFAULT_DATA_ROOT,
    require_seg: bool = True,
) -> list[CaseRecord]:
    """Discover BraTS patient directories sorted by case_id and validate NIfTI files."""
    root = Path(data_root)
    if not root.exists() or not root.is_dir():
        raise SplitConfigError(f"BraTS dataset root does not exist or is not a directory: {root}")

    cases: list[CaseRecord] = []
    for patient_dir in sorted(root.iterdir(), key=lambda p: p.name):
        if not patient_dir.is_dir() or patient_dir.name.startswith("."):
            continue

        case_id, _ = resolve_case_modalities(patient_dir)
        seg_file = patient_dir / f"{case_id}-seg.nii.gz"
        if require_seg and not seg_file.is_file():
            raise GroundTruthNotFoundError(
                f"Missing required ground-truth segmentation mask for '{case_id}': {seg_file}"
            )

        cases.append(
            CaseRecord(
                case_id=case_id,
                case_dir=patient_dir,
                seg_path=seg_file if seg_file.is_file() else None,
            )
        )

    return cases


def split_holdout_cases(
    cases: Sequence[CaseRecord],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_HOLDOUT_SEED,
) -> tuple[list[CaseRecord], list[CaseRecord]]:
    """Split cases with exact parity to src/data/dataset.py::split_holdout_data_list."""
    if not isinstance(val_fraction, (int, float)) or not math.isfinite(val_fraction):
        raise SplitConfigError(f"val_fraction must be a finite float in (0, 1), got {val_fraction!r}")
    if not (0.0 < float(val_fraction) < 1.0):
        raise SplitConfigError(f"val_fraction must be strictly between 0 and 1, got {val_fraction}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitConfigError(f"seed must be an integer, got {seed!r}")
    if len(cases) < 2:
        raise InsufficientCasesError(
            f"At least 2 cases are required for a holdout split, found {len(cases)}."
        )

    sorted_cases = sorted(cases, key=lambda record: record.case_id)
    shuffled = list(sorted_cases)
    random.Random(seed).shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * float(val_fraction)))
    if val_count >= len(shuffled):
        raise InsufficientCasesError(
            f"val_fraction={val_fraction} leaves no training cases for dataset size {len(shuffled)}."
        )

    val_cases = shuffled[-val_count:]
    train_cases = shuffled[:-val_count]
    return train_cases, val_cases


def load_validation_split(
    data_root: Path = DEFAULT_DATA_ROOT,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_HOLDOUT_SEED,
    require_seg: bool = True,
) -> list[CaseRecord]:
    """Load the deterministic holdout validation split from data_root."""
    cases = discover_brats_cases(data_root=data_root, require_seg=require_seg)
    _, val_cases = split_holdout_cases(cases=cases, val_fraction=val_fraction, seed=seed)
    return val_cases


def load_hardware_subset(
    data_root: Path = DEFAULT_DATA_ROOT,
    subset_size: int = DEFAULT_HARDWARE_SUBSET_SIZE,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_HOLDOUT_SEED,
    require_seg: bool = False,
) -> list[CaseRecord]:
    """Return a deterministic prefix of the validation holdout split for hardware profiling."""
    if isinstance(subset_size, bool) or not isinstance(subset_size, int) or subset_size < 1:
        raise InsufficientCasesError(f"subset_size must be an integer >= 1, got {subset_size!r}")

    val_cases = load_validation_split(
        data_root=data_root,
        val_fraction=val_fraction,
        seed=seed,
        require_seg=require_seg,
    )
    if subset_size > len(val_cases):
        raise InsufficientCasesError(
            f"Requested subset_size={subset_size} exceeds available validation split size {len(val_cases)}."
        )

    return val_cases[:subset_size]


def load_gt_region_masks(seg_path: Path) -> tuple[SegmentationMasks, tuple[float, float, float]]:
    """Load a BraTS seg.nii.gz volume and convert integer labels {1:NCR, 2:ED, 3:ET} to (WT, TC, ET)."""
    path = Path(seg_path)
    if not path.is_file():
        raise GroundTruthNotFoundError(f"Ground-truth segmentation NIfTI file not found: {path}")

    img = nib.load(str(path))
    if len(img.shape) < 3:
        raise ValueError(f"Expected 3D ground-truth NIfTI at {path}, got shape {img.shape}")
    zooms = img.header.get_zooms()
    if len(zooms) < 3:
        raise ValueError(f"Expected at least 3 NIfTI zooms at {path}, got {zooms}")

    voxel_spacing_mm = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    labels = np.rint(img.get_fdata()).astype(np.int32)

    wt = (labels == 1) | (labels == 2) | (labels == 3)
    tc = (labels == 1) | (labels == 3)
    et = labels == 3
    return SegmentationMasks(wt=wt, tc=tc, et=et), voxel_spacing_mm
