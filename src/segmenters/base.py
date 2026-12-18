"""BaseSegmenter ABC, typed SegmentationResult schemas, device helpers, and errors."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Optional

import numpy as np
import psutil
import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

BackendName = Literal["custom_unet", "monai_segresnet"]
REQUIRED_MODALITIES: tuple[str, str, str, str] = ("t1n", "t1c", "t2w", "t2f")


class SegmenterError(Exception):
    """Base exception for Layer 1 3D segmentation adapters."""


class UnsupportedBackendError(SegmenterError, ValueError):
    """Raised when an unknown segmenter backend name is requested."""


class InvalidDeviceError(SegmenterError, ValueError):
    """Raised when a device string is invalid or its accelerator is unavailable."""


class ModelNotLoadedError(SegmenterError, RuntimeError):
    """Raised when inference or inspection is attempted before load_model()."""


class CaseNotFoundError(SegmenterError, FileNotFoundError):
    """Raised when a BraTS patient folder or required modality NIfTI file is missing."""


class ModalityShapeMismatchError(SegmenterError, ValueError):
    """Raised when the four MRI modalities do not share identical 3D dimensions."""


class WeightsLoadError(SegmenterError, RuntimeError):
    """Raised when model weights or MONAI bundle assets cannot be loaded."""


class TumorVolumesML(BaseModel):
    """Physical tumor subregion volumes in milliliters (cm^3)."""

    model_config = ConfigDict(frozen=True)

    WT: float = Field(ge=0.0, allow_inf_nan=False, description="Whole Tumor volume in mL")
    TC: float = Field(ge=0.0, allow_inf_nan=False, description="Tumor Core volume in mL")
    ET: float = Field(ge=0.0, allow_inf_nan=False, description="Enhancing Tumor volume in mL")
    ED: float = Field(
        ge=0.0,
        allow_inf_nan=False,
        description="Edema volume (max(0, WT - TC)) in mL",
    )


class SegmentationResult(BaseModel):
    """Standardized, JSON-serializable output produced by every Layer 1 segmenter."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    backend: BackendName
    device: str
    volumes_ml: TumorVolumesML
    enhancing_to_wt_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    voxel_spacing_mm: tuple[float, float, float]
    volume_shape: tuple[int, int, int]
    peak_axial_slice: int = Field(ge=0)
    inference_time_sec: float = Field(ge=0.0, allow_inf_nan=False)
    peak_memory_gb: float = Field(ge=0.0, allow_inf_nan=False)
    overlay_path: Optional[str] = None

    @field_validator("voxel_spacing_mm")
    @classmethod
    def _validate_voxel_spacing(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(not math.isfinite(dim) or dim <= 0.0 for dim in value):
            raise ValueError(f"voxel_spacing_mm must contain positive finite values, got {value}")
        return value

    @field_validator("volume_shape")
    @classmethod
    def _validate_volume_shape(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(dim <= 0 for dim in value):
            raise ValueError(f"volume_shape must contain positive integers, got {value}")
        return value


@dataclass(frozen=True)
class SegmentationMasks:
    """Canonical boolean subregion masks aligned to the native NIfTI (H, W, D) grid."""

    wt: np.ndarray
    tc: np.ndarray
    et: np.ndarray


@dataclass(frozen=True)
class SegmentationBundle:
    """Combined JSON metadata result and native-grid binary masks."""

    result: SegmentationResult
    masks: SegmentationMasks


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda[:idx]', 'mps', or 'cpu' into a validated torch.device."""
    if not isinstance(device, str) or not device.strip():
        raise InvalidDeviceError(f"Device must be a non-empty string, got {device!r}")

    normalized = device.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if normalized == "cpu":
        return torch.device("cpu")

    if normalized == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise InvalidDeviceError("Requested device 'mps' is not available on this host.")
        return torch.device("mps")

    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise InvalidDeviceError(f"Requested device '{normalized}' is not available on this host.")
        if ":" in normalized:
            _, index_str = normalized.split(":", 1)
            if not index_str.isdigit():
                raise InvalidDeviceError(f"Invalid CUDA device index in '{device}'.")
            index = int(index_str)
            if index >= torch.cuda.device_count():
                raise InvalidDeviceError(
                    f"CUDA device index {index} out of range (count={torch.cuda.device_count()})."
                )
            return torch.device(f"cuda:{index}")
        return torch.device("cuda")

    raise InvalidDeviceError(
        f"Unsupported device '{device}'. Expected one of: 'auto', 'cuda', 'mps', 'cpu'."
    )


def synchronize_device(device: torch.device) -> None:
    """Synchronize accelerator execution before stopping latency timers."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    """Reset accelerator peak memory counters before an inference run."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def measure_peak_memory_gb(device: torch.device) -> float:
    """Return peak inference memory usage in GiB for cuda, mps, or cpu."""
    gib = float(1024**3)
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / gib, 4)

    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            current_alloc = int(torch.mps.current_allocated_memory())
            driver_fn = getattr(torch.mps, "driver_allocated_memory", None)
            driver_alloc = int(driver_fn()) if callable(driver_fn) else 0
            peak_bytes = max(current_alloc, driver_alloc)
            if peak_bytes > 0:
                return round(peak_bytes / gib, 4)
        except Exception:
            pass

    rss_bytes = psutil.Process().memory_info().rss
    return round(rss_bytes / gib, 4)


def resolve_case_modalities(
    case_dir: Path,
    modality_order: tuple[str, ...] = REQUIRED_MODALITIES,
) -> tuple[str, dict[str, Path]]:
    """Validate a BraTS patient directory and return (case_id, ordered modality paths)."""
    case_path = Path(case_dir)
    if not case_path.exists() or not case_path.is_dir():
        raise CaseNotFoundError(f"BraTS case directory does not exist: {case_path}")

    case_id = case_path.name
    modality_paths: dict[str, Path] = {}
    missing: list[Path] = []

    for modality in modality_order:
        file_path = case_path / f"{case_id}-{modality}.nii.gz"
        if not file_path.is_file():
            missing.append(file_path)
        else:
            modality_paths[modality] = file_path

    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise CaseNotFoundError(
            f"Missing required BraTS modality NIfTI file(s) for '{case_id}': {missing_str}"
        )

    return case_id, modality_paths


class BaseSegmenter(ABC):
    """Unified abstract interface for swappable 3D brain tumor segmentation backends."""

    backend_name: ClassVar[BackendName]
    modality_order: ClassVar[tuple[str, str, str, str]]

    def __init__(self) -> None:
        self._model: Optional[torch.nn.Module] = None
        self._device: Optional[torch.device] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._device is not None

    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise ModelNotLoadedError(
                f"Segmenter '{self.backend_name}' is not loaded. Call load_model() first."
            )
        return self._device

    def _require_loaded(self) -> tuple[torch.nn.Module, torch.device]:
        if self._model is None or self._device is None:
            raise ModelNotLoadedError(
                f"Segmenter '{self.backend_name}' is not loaded. Call load_model() first."
            )
        return self._model, self._device

    @abstractmethod
    def load_model(self, device: str = "auto") -> None:
        """Load model weights onto the resolved target device in eval mode."""

    @abstractmethod
    def predict_with_masks(
        self,
        case_dir: Path,
        save_overlay: bool = False,
        overlay_dir: Optional[Path] = None,
    ) -> SegmentationBundle:
        """Run full 3D inference and return both SegmentationResult and native-grid masks."""

    def predict(
        self,
        case_dir: Path,
        save_overlay: bool = False,
        overlay_dir: Optional[Path] = None,
    ) -> SegmentationResult:
        """Run full 3D inference and return the standardized SegmentationResult."""
        return self.predict_with_masks(
            case_dir=case_dir,
            save_overlay=save_overlay,
            overlay_dir=overlay_dir,
        ).result

    def parameter_count(self) -> int:
        """Return total trainable + non-trainable parameter count of the loaded model."""
        model, _ = self._require_loaded()
        return int(sum(param.numel() for param in model.parameters()))
