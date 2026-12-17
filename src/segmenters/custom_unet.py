"""Layer 1 adapter wrapping the Phase 1 custom 3D U-Net (src/model/model.py)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import ClassVar, Optional

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    ConcatItemsd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureType,
    LoadImaged,
    NormalizeIntensity,
    SpatialCrop,
)
from monai.transforms.utils import generate_spatial_bounding_box

from src.model.model import build_model
from src.segmenters.base import (
    BackendName,
    BaseSegmenter,
    SegmentationBundle,
    SegmentationMasks,
    SegmentationResult,
    WeightsLoadError,
    measure_peak_memory_gb,
    reset_peak_memory,
    resolve_case_modalities,
    resolve_device,
    synchronize_device,
)
from src.segmenters.quantify import (
    compute_enhancing_to_wt_ratio,
    compute_volumes_ml,
    find_peak_axial_slice,
    render_peak_slice_overlay,
    validate_modality_geometries,
)

DEFAULT_CHECKPOINT_PATH = Path("src/model/brats_unet_mps.pth")
DEFAULT_OVERLAY_DIR = Path("results/overlays")


def _mps_supports_conv_transpose3d() -> bool:
    """Probe whether the active PyTorch build natively supports ConvTranspose3d on MPS."""
    try:
        x = torch.zeros((1, 1, 2, 2, 2), device="mps")
        w = torch.zeros((1, 1, 2, 2, 2), device="mps")
        _ = F.conv_transpose3d(x, w)
        return True
    except (RuntimeError, NotImplementedError):
        return False


class _MPSSafeConvTranspose3d(torch.nn.Module):
    """Drop-in wrapper preserving ConvTranspose3d parameters when MPS lacks 3D transpose conv."""

    def __init__(self, conv: torch.nn.ConvTranspose3d) -> None:
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.stride = conv.stride
        self.padding = conv.padding
        self.output_padding = conv.output_padding
        self.groups = conv.groups
        self.dilation = conv.dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "mps":
            bias_cpu = self.bias.to("cpu") if self.bias is not None else None
            out = F.conv_transpose3d(
                x.to("cpu"),
                self.weight.to("cpu"),
                bias_cpu,
                stride=self.stride,
                padding=self.padding,
                output_padding=self.output_padding,
                groups=self.groups,
                dilation=self.dilation,
            )
            return out.to(x.device)
        return F.conv_transpose3d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            dilation=self.dilation,
        )


def _patch_mps_conv_transpose3d(module: torch.nn.Module) -> None:
    """Replace ConvTranspose3d layers with MPS-safe wrappers in place."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.ConvTranspose3d):
            setattr(module, name, _MPSSafeConvTranspose3d(child))
        else:
            _patch_mps_conv_transpose3d(child)


class CustomUNet3DSegmenter(BaseSegmenter):
    """Adapter for the Phase 1 3D U-Net trained on [t1n, t1c, t2w, t2f] inputs."""

    backend_name: ClassVar[BackendName] = "custom_unet"
    modality_order: ClassVar[tuple[str, str, str, str]] = ("t1n", "t1c", "t2w", "t2f")

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        roi_size: tuple[int, int, int] = (128, 128, 128),
        sw_overlap: float = 0.25,
        sw_batch_size: int = 1,
        prob_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path)
        self.roi_size = roi_size
        self.sw_overlap = sw_overlap
        self.sw_batch_size = sw_batch_size
        self.prob_threshold = prob_threshold

        keys = list(self.modality_order)
        self._load_stack_transform = Compose(
            [
                LoadImaged(keys=keys, reader="NibabelReader"),
                EnsureChannelFirstd(keys=keys),
                ConcatItemsd(keys=keys, name="image", dim=0),
                DeleteItemsd(keys=keys),
            ]
        )
        self._normalize_transform = NormalizeIntensity(nonzero=True, channel_wise=True)
        self._to_tensor_transform = EnsureType(data_type="tensor", track_meta=False)

    def _build_network(self) -> torch.nn.Module:
        return build_model()

    def load_model(self, device: str = "auto") -> None:
        target_device = resolve_device(device)
        if not self.checkpoint_path.is_file():
            raise WeightsLoadError(
                f"CustomUNet3D checkpoint not found at '{self.checkpoint_path}'."
            )

        try:
            model = self._build_network().to(target_device)
            try:
                state_dict = torch.load(
                    self.checkpoint_path,
                    map_location=target_device,
                    weights_only=True,
                )
            except TypeError:
                state_dict = torch.load(self.checkpoint_path, map_location=target_device)
            model.load_state_dict(state_dict)
            if target_device.type == "mps" and not _mps_supports_conv_transpose3d():
                _patch_mps_conv_transpose3d(model)
            model.eval()
        except Exception as exc:
            raise WeightsLoadError(
                f"Failed to load CustomUNet3D weights from '{self.checkpoint_path}': {exc}"
            ) from exc

        self._model = model
        self._device = target_device

    @staticmethod
    def _atomic_to_canonical_regions(
        pred_binary: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map atomic sigmoid channels [0: NCR, 1: ED, 2: ET] -> (WT, TC, ET)."""
        ncr = pred_binary[0].astype(bool, copy=False)
        ed = pred_binary[1].astype(bool, copy=False)
        et = pred_binary[2].astype(bool, copy=False)
        wt = ncr | ed | et
        tc = ncr | et
        return wt, tc, et

    def predict_with_masks(
        self,
        case_dir: Path,
        save_overlay: bool = False,
        overlay_dir: Optional[Path] = None,
    ) -> SegmentationBundle:
        model, device = self._require_loaded()
        case_id, modality_paths = resolve_case_modalities(case_dir, self.modality_order)
        volume_shape, voxel_spacing_mm = validate_modality_geometries(modality_paths)

        reset_peak_memory(device)
        synchronize_device(device)
        start_time = time.perf_counter()

        loaded = self._load_stack_transform({k: str(v) for k, v in modality_paths.items()})
        stacked_image = loaded["image"]

        t1c_raw: Optional[np.ndarray] = None
        t2f_raw: Optional[np.ndarray] = None
        if save_overlay:
            # modality_order is ("t1n", "t1c", "t2w", "t2f")
            t1c_raw = np.asarray(stacked_image[1], dtype=np.float32)
            t2f_raw = np.asarray(stacked_image[3], dtype=np.float32)

        box_start, box_end = generate_spatial_bounding_box(stacked_image)
        if any(int(e) <= int(s) for s, e in zip(box_start, box_end)):
            box_start = [0, 0, 0]
            box_end = list(volume_shape)
            cropped = stacked_image
        else:
            cropped = SpatialCrop(roi_start=box_start, roi_end=box_end)(stacked_image)

        normalized = self._normalize_transform(cropped)
        input_tensor = self._to_tensor_transform(normalized).unsqueeze(0).to(device)

        with torch.inference_mode():
            logits = sliding_window_inference(
                inputs=input_tensor,
                roi_size=self.roi_size,
                sw_batch_size=self.sw_batch_size,
                predictor=model,
                overlap=self.sw_overlap,
            )
            pred_binary = (torch.sigmoid(logits)[0] > self.prob_threshold).detach().cpu().numpy()

        del input_tensor, logits
        synchronize_device(device)
        elapsed_sec = time.perf_counter() - start_time
        peak_mem_gb = measure_peak_memory_gb(device)

        wt_crop, tc_crop, et_crop = self._atomic_to_canonical_regions(pred_binary)

        wt_full = np.zeros(volume_shape, dtype=bool)
        tc_full = np.zeros(volume_shape, dtype=bool)
        et_full = np.zeros(volume_shape, dtype=bool)
        crop_slices = tuple(slice(int(s), int(e)) for s, e in zip(box_start, box_end))
        wt_full[crop_slices] = wt_crop
        tc_full[crop_slices] = tc_crop
        et_full[crop_slices] = et_crop

        masks = SegmentationMasks(wt=wt_full, tc=tc_full, et=et_full)
        volumes_ml = compute_volumes_ml(masks.wt, masks.tc, masks.et, voxel_spacing_mm)
        enhancing_ratio = compute_enhancing_to_wt_ratio(volumes_ml)
        peak_slice = find_peak_axial_slice(masks.wt)

        overlay_path_str: Optional[str] = None
        if save_overlay and t1c_raw is not None and t2f_raw is not None:
            target_dir = Path(overlay_dir) if overlay_dir is not None else DEFAULT_OVERLAY_DIR
            out_file = target_dir / f"{case_id}_{self.backend_name}_peak_z{peak_slice}.png"
            saved_path = render_peak_slice_overlay(
                t1c_volume=t1c_raw,
                t2f_volume=t2f_raw,
                masks=masks,
                peak_axial_slice=peak_slice,
                case_id=case_id,
                backend=self.backend_name,
                output_path=out_file,
            )
            overlay_path_str = str(saved_path)

        result = SegmentationResult(
            case_id=case_id,
            backend=self.backend_name,
            device=str(device),
            volumes_ml=volumes_ml,
            enhancing_to_wt_ratio=enhancing_ratio,
            voxel_spacing_mm=voxel_spacing_mm,
            volume_shape=volume_shape,
            peak_axial_slice=peak_slice,
            inference_time_sec=round(elapsed_sec, 4),
            peak_memory_gb=peak_mem_gb,
            overlay_path=overlay_path_str,
        )
        return SegmentationBundle(result=result, masks=masks)
