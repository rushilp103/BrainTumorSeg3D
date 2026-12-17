"""Layer 1 adapter wrapping MONAI's pretrained brats_mri_segmentation (SegResNet) bundle."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import ClassVar, Optional

import numpy as np
import torch
import torch.nn.functional as F
from monai.bundle import ConfigParser, download as monai_bundle_download
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet
from monai.transforms import (
    Compose,
    ConcatItemsd,
    DeleteItemsd,
    EnsureChannelFirstd,
    Invertd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    Spacingd,
)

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

DEFAULT_BUNDLE_DIR = Path("models/bundles")
DEFAULT_BUNDLE_NAME = "brats_mri_segmentation"
DEFAULT_OVERLAY_DIR = Path("results/overlays")


class _MPSSafeTrilinearUpsample(torch.nn.Module):
    """Drop-in wrapper for nn.Upsample(mode='trilinear') on PyTorch MPS."""

    def __init__(self, upsample: torch.nn.Upsample) -> None:
        super().__init__()
        self.size = upsample.size
        self.scale_factor = upsample.scale_factor
        self.mode = upsample.mode
        self.align_corners = upsample.align_corners
        self.recompute_scale_factor = upsample.recompute_scale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "mps":
            out = F.interpolate(
                x.to("cpu"),
                size=self.size,
                scale_factor=self.scale_factor,
                mode=self.mode,
                align_corners=self.align_corners,
                recompute_scale_factor=self.recompute_scale_factor,
            )
            return out.to(x.device)
        return F.interpolate(
            x,
            size=self.size,
            scale_factor=self.scale_factor,
            mode=self.mode,
            align_corners=self.align_corners,
            recompute_scale_factor=self.recompute_scale_factor,
        )


def _patch_mps_trilinear_upsample(module: torch.nn.Module) -> None:
    """Replace 3D trilinear nn.Upsample modules with MPS-safe wrappers in place."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Upsample) and child.mode == "trilinear":
            setattr(module, name, _MPSSafeTrilinearUpsample(child))
        else:
            _patch_mps_trilinear_upsample(child)


class MONAISegResNetSegmenter(BaseSegmenter):
    """Adapter for MONAI's pretrained BraTS SegResNet bundle ([t1c, t1n, t2w, t2f])."""

    backend_name: ClassVar[BackendName] = "monai_segresnet"
    modality_order: ClassVar[tuple[str, str, str, str]] = ("t1c", "t1n", "t2w", "t2f")

    def __init__(
        self,
        bundle_dir: Path = DEFAULT_BUNDLE_DIR,
        bundle_name: str = DEFAULT_BUNDLE_NAME,
        roi_size: tuple[int, int, int] = (240, 240, 160),
        sw_overlap: float = 0.5,
        sw_batch_size: int = 1,
        prob_threshold: float = 0.5,
        download_if_missing: bool = True,
    ) -> None:
        super().__init__()
        self.bundle_dir = Path(bundle_dir)
        self.bundle_name = bundle_name
        self.roi_size = roi_size
        self.sw_overlap = sw_overlap
        self.sw_batch_size = sw_batch_size
        self.prob_threshold = prob_threshold
        self.download_if_missing = download_if_missing

        keys = list(self.modality_order)
        self._load_stack_transform = Compose(
            [
                LoadImaged(keys=keys, reader="NibabelReader"),
                EnsureChannelFirstd(keys=keys),
                ConcatItemsd(keys=keys, name="image", dim=0),
                DeleteItemsd(keys=keys),
            ]
        )
        self._spatial_transform = Compose(
            [
                Orientationd(keys="image", axcodes="RAS", labels=None),
                Spacingd(keys="image", pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            ]
        )
        self._normalize_transform = NormalizeIntensityd(
            keys="image",
            nonzero=True,
            channel_wise=True,
        )
        self._invert_transform = Invertd(
            keys="pred",
            transform=self._spatial_transform,
            orig_keys="image",
            nearest_interp=True,
            to_tensor=True,
        )

    @property
    def bundle_root(self) -> Path:
        return self.bundle_dir / self.bundle_name

    def _ensure_bundle_downloaded(self) -> Path:
        weights_path = self.bundle_root / "models" / "model.pt"
        if weights_path.is_file():
            return weights_path

        if not self.download_if_missing:
            raise WeightsLoadError(
                f"MONAI bundle weights not found at '{weights_path}' and download_if_missing=False."
            )

        try:
            self.bundle_dir.mkdir(parents=True, exist_ok=True)
            monai_bundle_download(name=self.bundle_name, bundle_dir=str(self.bundle_dir))
        except Exception as exc:
            raise WeightsLoadError(
                f"Failed to download MONAI bundle '{self.bundle_name}' into '{self.bundle_dir}': {exc}"
            ) from exc

        if not weights_path.is_file():
            raise WeightsLoadError(
                f"MONAI bundle download completed but weights were not found at '{weights_path}'."
            )
        return weights_path

    def _build_network(self) -> torch.nn.Module:
        config_path = self.bundle_root / "configs" / "inference.json"
        if config_path.is_file():
            parser = ConfigParser()
            parser.read_config(str(config_path))
            if "network_def" in parser:
                return parser.get_parsed_content("network_def")

        return SegResNet(
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            init_filters=16,
            in_channels=4,
            out_channels=3,
            dropout_prob=0.2,
        )

    def load_model(self, device: str = "auto") -> None:
        target_device = resolve_device(device)
        weights_path = self._ensure_bundle_downloaded()

        try:
            model = self._build_network().to(target_device)
            try:
                state_dict = torch.load(
                    weights_path,
                    map_location=target_device,
                    weights_only=True,
                )
            except TypeError:
                state_dict = torch.load(weights_path, map_location=target_device)
            model.load_state_dict(state_dict)
            if target_device.type == "mps":
                _patch_mps_trilinear_upsample(model)
            model.eval()
        except Exception as exc:
            raise WeightsLoadError(
                f"Failed to load MONAI SegResNet weights from '{weights_path}': {exc}"
            ) from exc

        self._model = model
        self._device = target_device

    @staticmethod
    def _composite_to_canonical_regions(
        pred_binary: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map bundle composite sigmoid channels [0: TC, 1: WT, 2: ET] -> (WT, TC, ET)."""
        tc = pred_binary[0].astype(bool, copy=False)
        wt = pred_binary[1].astype(bool, copy=False)
        et = pred_binary[2].astype(bool, copy=False)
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
        native_image = loaded["image"]

        t1c_raw: Optional[np.ndarray] = None
        t2f_raw: Optional[np.ndarray] = None
        if save_overlay:
            # modality_order is ("t1c", "t1n", "t2w", "t2f")
            t1c_raw = np.asarray(native_image[0], dtype=np.float32)
            t2f_raw = np.asarray(native_image[3], dtype=np.float32)

        spatial_data = self._spatial_transform({"image": native_image})
        spatial_image = spatial_data["image"]
        normalized_data = self._normalize_transform({"image": spatial_image.clone()})
        input_tensor = normalized_data["image"].as_tensor().unsqueeze(0).to(device=device, dtype=torch.float32)

        with torch.inference_mode():
            logits = sliding_window_inference(
                inputs=input_tensor,
                roi_size=self.roi_size,
                sw_batch_size=self.sw_batch_size,
                predictor=model,
                overlap=self.sw_overlap,
            )
            pred_binary_spatial = (torch.sigmoid(logits)[0] > self.prob_threshold).to(
                device="cpu",
                dtype=torch.float32,
            )

        del input_tensor, logits
        synchronize_device(device)
        elapsed_sec = time.perf_counter() - start_time
        peak_mem_gb = measure_peak_memory_gb(device)

        pred_meta = MetaTensor(
            pred_binary_spatial,
            meta=copy.deepcopy(spatial_image.meta),
            applied_operations=copy.deepcopy(spatial_image.applied_operations),
        )
        inverted = self._invert_transform({"pred": pred_meta, "image": spatial_image})
        pred_native = (inverted["pred"].as_tensor().numpy() > 0.5)

        if pred_native.shape[1:] != volume_shape:
            raise RuntimeError(
                f"Inverted MONAI prediction shape {pred_native.shape[1:]} does not match "
                f"native NIfTI shape {volume_shape}."
            )

        wt_full, tc_full, et_full = self._composite_to_canonical_regions(pred_native)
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
