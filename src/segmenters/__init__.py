"""Layer 1 unified 3D segmenter adapters and factory."""

from __future__ import annotations

from typing import Any

from src.segmenters.base import (
    REQUIRED_MODALITIES,
    BackendName,
    BaseSegmenter,
    CaseNotFoundError,
    InvalidDeviceError,
    ModalityShapeMismatchError,
    ModelNotLoadedError,
    SegmentationBundle,
    SegmentationMasks,
    SegmentationResult,
    SegmenterError,
    TumorVolumesML,
    UnsupportedBackendError,
    WeightsLoadError,
    resolve_case_modalities,
    resolve_device,
)
from src.segmenters.custom_unet import CustomUNet3DSegmenter
from src.segmenters.monai_segresnet import MONAISegResNetSegmenter

SUPPORTED_BACKENDS: dict[str, type[BaseSegmenter]] = {
    "custom_unet": CustomUNet3DSegmenter,
    "monai_segresnet": MONAISegResNetSegmenter,
}


def get_segmenter(
    backend: BackendName,
    device: str = "auto",
    **kwargs: Any,
) -> BaseSegmenter:
    """Instantiate and load a Layer 1 3D segmenter backend onto the requested device."""
    backend_cls = SUPPORTED_BACKENDS.get(backend)
    if backend_cls is None:
        valid = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise UnsupportedBackendError(
            f"Unsupported segmenter backend '{backend}'. Valid backends: {valid}."
        )
    segmenter = backend_cls(**kwargs)
    segmenter.load_model(device=device)
    return segmenter


__all__ = [
    "BackendName",
    "BaseSegmenter",
    "CaseNotFoundError",
    "CustomUNet3DSegmenter",
    "InvalidDeviceError",
    "MONAISegResNetSegmenter",
    "ModalityShapeMismatchError",
    "ModelNotLoadedError",
    "REQUIRED_MODALITIES",
    "SUPPORTED_BACKENDS",
    "SegmentationBundle",
    "SegmentationMasks",
    "SegmentationResult",
    "SegmenterError",
    "TumorVolumesML",
    "UnsupportedBackendError",
    "WeightsLoadError",
    "get_segmenter",
    "resolve_case_modalities",
    "resolve_device",
]
