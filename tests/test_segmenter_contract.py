"""Automated unit contract tests and real-data parity integration tests for Layer 1."""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import pytest
import torch
from pydantic import ValidationError

from src.segmenters import (
    BaseSegmenter,
    CaseNotFoundError,
    CustomUNet3DSegmenter,
    InvalidDeviceError,
    ModalityShapeMismatchError,
    ModelNotLoadedError,
    MONAISegResNetSegmenter,
    SegmentationMasks,
    SegmentationResult,
    TumorVolumesML,
    UnsupportedBackendError,
    WeightsLoadError,
    get_segmenter,
    resolve_device,
)
from src.segmenters.quantify import (
    compute_enhancing_to_wt_ratio,
    compute_region_dice,
    compute_volumes_ml,
    find_peak_axial_slice,
    read_nifti_geometry,
    render_peak_slice_overlay,
)

_WORKSPACE_TMP_ROOT = Path(__file__).resolve().parent.parent / ".tmp" / "test_segmenter_contract"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Iterator[Path]:
    """Workspace-relative temp directory under .tmp/ with guaranteed teardown cleanup."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)
    case_tmp = _WORKSPACE_TMP_ROOT / safe_name
    if case_tmp.exists():
        shutil.rmtree(case_tmp, ignore_errors=True)
    case_tmp.mkdir(parents=True, exist_ok=True)
    try:
        yield case_tmp
    finally:
        shutil.rmtree(case_tmp, ignore_errors=True)
        if _WORKSPACE_TMP_ROOT.exists() and not any(_WORKSPACE_TMP_ROOT.iterdir()):
            _WORKSPACE_TMP_ROOT.rmdir()


def _write_synthetic_brats_case(
    base_dir: Path,
    case_id: str = "BraTS-SYNTH-00001-000",
    shape: tuple[int, int, int] = (32, 32, 24),
    spacing: tuple[float, float, float] = (1.0, 1.5, 2.0),
    lps_affine: bool = False,
    omit_modality: Optional[str] = None,
    mismatch_modality: Optional[str] = None,
) -> Path:
    """Create a synthetic 4-modality BraTS patient folder without seg.nii.gz."""
    case_dir = base_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    signs = (-1.0, -1.0, 1.0) if lps_affine else (1.0, 1.0, 1.0)
    affine = np.diag([signs[0] * spacing[0], signs[1] * spacing[1], signs[2] * spacing[2], 1.0])

    # Distinct per-modality nonzero spatial patterns so channel order is verifiable
    # even after channel-wise z-score normalization.
    base_specs = {
        "t1n": (4, 10),
        "t1c": (6, 14),
        "t2w": (8, 18),
        "t2f": (10, 22),
    }

    for modality, (lo, hi) in base_specs.items():
        if modality == omit_modality:
            continue
        mod_shape = (shape[0] + 2, shape[1], shape[2]) if modality == mismatch_modality else shape
        arr = np.zeros(mod_shape, dtype=np.float32)
        # Brain foreground box [4:28, 4:28, 4:20]
        arr[4 : mod_shape[0] - 4, 4 : mod_shape[1] - 4, 4 : mod_shape[2] - 4] = 10.0
        # Modality-specific high-intensity landmark block inside foreground
        arr[lo:hi, 6:12, 6:12] = 100.0
        img = nib.Nifti1Image(arr, affine)
        nib.save(img, str(case_dir / f"{case_id}-{modality}.nii.gz"))

    return case_dir


class _DummyAtomicNet(torch.nn.Module):
    """Deterministic 3-channel network for testing CustomUNet3DSegmenter."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.seen_channel_means: list[float] = []
        self.seen_landmark_Argmax: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Record per-channel mean at modality-specific landmarks to prove [t1n, t1c, t2w, t2f] order
        # After cropping [4:28, 4:28, 4:20], landmark (4,6,6) is at local (0,2,2) -> t1n peak,
        # while local (6,2,2) -> t2f peak.
        self.seen_channel_means = [float(x[0, c].mean().item()) for c in range(4)]
        b, _, h, w, d = x.shape
        out = torch.full((b, 3, h, w, d), -10.0, device=x.device, dtype=x.dtype)
        # Channel 0 (NCR): [2:6, 2:6, 4:8] (64 voxels)
        out[:, 0, 2:6, 2:6, 4:8] = 10.0
        # Channel 1 (ED): [2:10, 2:10, 4:8] (256 voxels, encloses NCR & ET)
        out[:, 1, 2:10, 2:10, 4:8] = 10.0
        # Channel 2 (ET): [2:4, 2:4, 4:6] (8 voxels, subset of NCR)
        out[:, 2, 2:4, 2:4, 4:6] = 10.0
        return out + 0.0 * self.dummy_param


class _DummyCompositeNet(torch.nn.Module):
    """Deterministic 3-channel network for testing MONAISegResNetSegmenter."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.recorded_input: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.recorded_input = x.detach().cpu().clone()
        b, _, h, w, d = x.shape
        out = torch.full((b, 3, h, w, d), -10.0, device=x.device, dtype=x.dtype)
        # Asymmetric corner in RAS space to verify Invertd flips back to LPS correctly:
        # ch0 = TC (32 voxels), ch1 = WT (128 voxels), ch2 = ET (16 voxels)
        out[:, 1, 2:10, 2:6, 4:8] = 10.0  # WT
        out[:, 0, 2:6, 2:4, 4:8] = 10.0   # TC
        out[:, 2, 2:4, 2:4, 4:8] = 10.0   # ET
        return out + 0.0 * self.dummy_param


# ---------------------------------------------------------------------------
# Offline Unit Tests (AC-01 .. AC-05, AC-07 .. AC-10)
# ---------------------------------------------------------------------------


def test_factory_rejects_unknown_backend() -> None:
    with pytest.raises(UnsupportedBackendError):
        get_segmenter("unknown_backend", device="cpu")  # type: ignore[arg-type]


def test_resolve_device_validation() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cuda", "mps", "cpu"}

    with pytest.raises(InvalidDeviceError):
        resolve_device("tpu")
    with pytest.raises(InvalidDeviceError):
        resolve_device("")
    if not torch.cuda.is_available():
        with pytest.raises(InvalidDeviceError):
            resolve_device("cuda")


def test_model_not_loaded_guards(tmp_path: Path) -> None:
    case_dir = _write_synthetic_brats_case(tmp_path)
    seg = CustomUNet3DSegmenter(checkpoint_path=tmp_path / "missing.pth")
    assert not seg.is_loaded

    with pytest.raises(ModelNotLoadedError):
        _ = seg.device
    with pytest.raises(ModelNotLoadedError):
        seg.parameter_count()
    with pytest.raises(ModelNotLoadedError):
        seg.predict(case_dir)
    with pytest.raises(ModelNotLoadedError):
        seg.predict_with_masks(case_dir)


def test_weights_load_errors(tmp_path: Path) -> None:
    custom = CustomUNet3DSegmenter(checkpoint_path=tmp_path / "does_not_exist.pth")
    with pytest.raises(WeightsLoadError):
        custom.load_model("cpu")

    monai_seg = MONAISegResNetSegmenter(
        bundle_dir=tmp_path / "empty_bundles",
        download_if_missing=False,
    )
    with pytest.raises(WeightsLoadError):
        monai_seg.load_model("cpu")


def test_missing_case_and_shape_mismatch_errors(tmp_path: Path) -> None:
    ckpt = tmp_path / "dummy.pth"
    net = _DummyAtomicNet()
    torch.save(net.state_dict(), ckpt)

    class _TestCustom(CustomUNet3DSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return _DummyAtomicNet()

    seg = _TestCustom(checkpoint_path=ckpt, roi_size=(16, 16, 16))
    seg.load_model("cpu")

    with pytest.raises(CaseNotFoundError):
        seg.predict(tmp_path / "nonexistent_case")

    incomplete = _write_synthetic_brats_case(tmp_path, case_id="case_missing_t2f", omit_modality="t2f")
    with pytest.raises(CaseNotFoundError):
        seg.predict(incomplete)

    mismatched = _write_synthetic_brats_case(
        tmp_path, case_id="case_bad_shape", mismatch_modality="t2w"
    )
    with pytest.raises(ModalityShapeMismatchError):
        seg.predict(mismatched)


def test_quantify_volumes_ml_ratio_peak_slice_and_dice() -> None:
    shape = (10, 10, 8)
    wt = np.zeros(shape, dtype=bool)
    tc = np.zeros(shape, dtype=bool)
    et = np.zeros(shape, dtype=bool)

    # Non-isotropic spacing: (0.5, 0.5, 2.0) mm => 0.5 mm^3 = 0.0005 mL per voxel
    spacing = (0.5, 0.5, 2.0)
    wt[1:5, 1:5, 3] = True  # 16 voxels at z=3
    wt[1:3, 1:3, 5] = True  # 4 voxels at z=5  => total 20 voxels = 0.01 mL
    tc[1:3, 1:5, 3] = True  # 8 voxels = 0.004 mL
    et[1:3, 1:3, 3] = True  # 4 voxels = 0.002 mL

    vols = compute_volumes_ml(wt, tc, et, spacing)
    assert abs(vols.WT - 0.01) < 1e-6
    assert abs(vols.TC - 0.004) < 1e-6
    assert abs(vols.ET - 0.002) < 1e-6
    assert abs(vols.ED - 0.006) < 1e-6
    assert abs(compute_enhancing_to_wt_ratio(vols) - 0.2) < 1e-6
    assert find_peak_axial_slice(wt) == 3

    # Independent sigmoid edge case where TC > WT -> ED must clamp to 0.0
    vols_clamped = compute_volumes_ml(et, tc, et, spacing)
    assert vols_clamped.ED == 0.0

    # Empty tumor edge case -> no ZeroDivisionError and deterministic center slice D // 2
    empty = np.zeros(shape, dtype=bool)
    vols_empty = compute_volumes_ml(empty, empty, empty, spacing)
    assert vols_empty == TumorVolumesML(WT=0.0, TC=0.0, ET=0.0, ED=0.0)
    assert compute_enhancing_to_wt_ratio(vols_empty) == 0.0
    assert find_peak_axial_slice(empty) == shape[2] // 2

    # Dice helper
    assert compute_region_dice(empty, empty) == 1.0
    assert abs(compute_region_dice(wt, wt) - 1.0) < 1e-9
    assert abs(compute_region_dice(tc, wt) - (2 * 8) / (8 + 20)) < 1e-9


def test_custom_unet_contract_native_grid_channel_order_and_overlay(tmp_path: Path) -> None:
    shape = (32, 32, 24)
    spacing = (1.0, 1.5, 2.0)  # 3.0 mm^3 = 0.003 mL/voxel
    case_dir = _write_synthetic_brats_case(tmp_path, shape=shape, spacing=spacing)

    dummy_net = _DummyAtomicNet()
    ckpt = tmp_path / "dummy_custom.pth"
    torch.save(dummy_net.state_dict(), ckpt)

    class _TestCustom(CustomUNet3DSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return _DummyAtomicNet()

    seg = _TestCustom(checkpoint_path=ckpt, roi_size=(24, 24, 16), sw_overlap=0.25)
    seg.load_model("cpu")
    assert seg.is_loaded
    assert seg.parameter_count() == 1
    assert seg.modality_order == ("t1n", "t1c", "t2w", "t2f")

    overlay_dir = tmp_path / "overlays"
    bundle = seg.predict_with_masks(case_dir, save_overlay=True, overlay_dir=overlay_dir)
    res = bundle.result

    # Native grid shape & region counts
    assert bundle.masks.wt.shape == shape
    assert bundle.masks.tc.shape == shape
    assert bundle.masks.et.shape == shape
    assert int(bundle.masks.wt.sum()) == 256
    assert int(bundle.masks.tc.sum()) == 64
    assert int(bundle.masks.et.sum()) == 8

    # Physical volumes (0.003 mL/voxel)
    assert abs(res.volumes_ml.WT - 256 * 0.003) < 1e-6
    assert abs(res.volumes_ml.TC - 64 * 0.003) < 1e-6
    assert abs(res.volumes_ml.ET - 8 * 0.003) < 1e-6
    assert abs(res.volumes_ml.ED - (256 - 64) * 0.003) < 1e-6
    assert abs(res.enhancing_to_wt_ratio - (8 / 256)) < 1e-5
    assert res.voxel_spacing_mm == spacing
    assert res.volume_shape == shape
    assert 0 <= res.peak_axial_slice < shape[2]
    assert res.inference_time_sec >= 0.0
    assert res.peak_memory_gb >= 0.0

    # Overlay created and non-empty
    assert res.overlay_path is not None
    overlay_file = Path(res.overlay_path)
    assert overlay_file.is_file() and overlay_file.stat().st_size > 1000

    # JSON round-trip contract for downstream llama.cpp tool calling
    payload = res.model_dump_json()
    parsed = json.loads(payload)
    rehydrated = SegmentationResult.model_validate(parsed)
    assert rehydrated == res

    # save_overlay=False produces overlay_path=None
    res_no_overlay = seg.predict(case_dir, save_overlay=False)
    assert res_no_overlay.overlay_path is None


def test_monai_segresnet_channel_order_composite_mapping_and_lps_inversion(tmp_path: Path) -> None:
    shape = (32, 32, 24)
    spacing = (1.0, 1.0, 1.0)
    # LPS affine ensures Orientationd('RAS') flips axes and Invertd flips them back!
    case_dir = _write_synthetic_brats_case(
        tmp_path,
        case_id="BraTS-SYNTH-LPS-001",
        shape=shape,
        spacing=spacing,
        lps_affine=True,
    )

    bundle_root = tmp_path / "bundles" / "brats_mri_segmentation"
    (bundle_root / "models").mkdir(parents=True)
    dummy_net = _DummyCompositeNet()
    torch.save(dummy_net.state_dict(), bundle_root / "models" / "model.pt")

    created_nets: list[_DummyCompositeNet] = []

    class _TestMONAI(MONAISegResNetSegmenter):
        def _build_network(self) -> torch.nn.Module:
            net = _DummyCompositeNet()
            created_nets.append(net)
            return net

    seg = _TestMONAI(
        bundle_dir=tmp_path / "bundles",
        roi_size=(32, 32, 24),
        sw_overlap=0.25,
        download_if_missing=False,
    )
    seg.load_model("cpu")
    assert seg.modality_order == ("t1c", "t1n", "t2w", "t2f")

    bundle = seg.predict_with_masks(case_dir, save_overlay=False)
    res = bundle.result

    # Verify channel 0 is t1c (landmark 6:14 -> 8 voxels along x) and channel 1 is t1n (4:10 -> 6 voxels)
    recorded = created_nets[0].recorded_input
    assert recorded is not None and tuple(recorded.shape) == (1, 4, 32, 32, 24)
    # Positive z-score voxels correspond to the 100.0 landmark blocks:
    ch0_pos = int((recorded[0, 0] > 1.0).sum().item())  # t1c: 8 * 6 * 6 = 288
    ch1_pos = int((recorded[0, 1] > 1.0).sum().item())  # t1n: 6 * 6 * 6 = 216
    ch2_pos = int((recorded[0, 2] > 1.0).sum().item())  # t2w: 10 * 6 * 6 = 360
    ch3_pos = int((recorded[0, 3] > 1.0).sum().item())  # t2f: 12 * 6 * 6 = 432
    assert (ch0_pos, ch1_pos, ch2_pos, ch3_pos) == (288, 216, 360, 432)

    # Verify native shape & composite [0: TC, 1: WT, 2: ET] -> (WT, TC, ET) counts
    assert bundle.masks.wt.shape == shape
    assert int(bundle.masks.wt.sum()) == 128
    assert int(bundle.masks.tc.sum()) == 32
    assert int(bundle.masks.et.sum()) == 16

    # Verify LPS inversion moved the RAS [2:10, 2:6, 4:8] blob to the opposite x/y corner [22:30, 26:30, 4:8]!
    assert bundle.masks.wt[22:30, 26:30, 4:8].all()
    assert not bundle.masks.wt[2:10, 2:6, 4:8].any()
    assert res.backend == "monai_segresnet"
    assert abs(res.volumes_ml.WT - 0.128) < 1e-6
    assert abs(res.volumes_ml.TC - 0.032) < 1e-6
    assert abs(res.volumes_ml.ET - 0.016) < 1e-6
    assert abs(res.volumes_ml.ED - 0.096) < 1e-6


# ---------------------------------------------------------------------------
# Comprehensive AC-01 .. AC-10 and Adversarial Unit Tests
# ---------------------------------------------------------------------------


class _DummyEmptyNet(torch.nn.Module):
    """Deterministic network emitting all-negative logits (empty tumor)."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w, d = x.shape
        return torch.full((b, 3, h, w, d), -10.0, device=x.device, dtype=x.dtype) + 0.0 * self.dummy_param


class _DummySingleVoxelNet(torch.nn.Module):
    """Deterministic network safe for arbitrarily tiny 3D volumes (down to 1x1x1)."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w, d = x.shape
        out = torch.full((b, 3, h, w, d), -10.0, device=x.device, dtype=x.dtype)
        out[:, :, 0, 0, 0] = 10.0
        return out + 0.0 * self.dummy_param


def _build_loaded_custom_unit_segmenter(
    base_dir: Path,
    net_cls: type[torch.nn.Module] = _DummyAtomicNet,
    roi_size: tuple[int, int, int] = (24, 24, 16),
    sw_overlap: float = 0.25,
) -> CustomUNet3DSegmenter:
    ckpt = base_dir / f"{net_cls.__name__}_custom.pth"
    torch.save(net_cls().state_dict(), ckpt)

    class _UnitCustom(CustomUNet3DSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return net_cls()

    seg = _UnitCustom(checkpoint_path=ckpt, roi_size=roi_size, sw_overlap=sw_overlap)
    seg.load_model("cpu")
    return seg


def _build_loaded_monai_unit_segmenter(
    base_dir: Path,
    net_cls: type[torch.nn.Module] = _DummyCompositeNet,
    roi_size: tuple[int, int, int] = (32, 32, 24),
    sw_overlap: float = 0.25,
    bundle_name: str = "brats_mri_segmentation",
) -> MONAISegResNetSegmenter:
    bundle_dir = base_dir / f"bundles_{net_cls.__name__}"
    models_dir = bundle_dir / bundle_name / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net_cls().state_dict(), models_dir / "model.pt")

    class _UnitMONAI(MONAISegResNetSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return net_cls()

    seg = _UnitMONAI(
        bundle_dir=bundle_dir,
        bundle_name=bundle_name,
        roi_size=roi_size,
        sw_overlap=sw_overlap,
        download_if_missing=False,
    )
    seg.load_model("cpu")
    return seg


def _write_uniform_case(
    base_dir: Path,
    case_id: str,
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    fill_value: float = 10.0,
    include_seg: bool = False,
) -> Path:
    """Create a 4-modality synthetic case supporting tiny shapes and all-zero volumes."""
    case_dir = base_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    for idx, modality in enumerate(("t1n", "t1c", "t2w", "t2f")):
        arr = np.full(shape, fill_value, dtype=np.float32)
        if fill_value > 0.0 and shape[0] >= 2:
            arr[0, 0, 0] = fill_value * (idx + 2)
        nib.save(nib.Nifti1Image(arr, affine), str(case_dir / f"{case_id}-{modality}.nii.gz"))
    if include_seg:
        seg_arr = np.zeros(shape, dtype=np.uint8)
        seg_arr[0, 0, 0] = 3
        nib.save(nib.Nifti1Image(seg_arr, affine), str(case_dir / f"{case_id}-seg.nii.gz"))
    return case_dir


# --- AC-01: Factory & Device Resolution ---


def test_ac01_factory_success_and_kwarg_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_ckpt = tmp_path / "factory_custom.pth"
    torch.save(_DummyAtomicNet().state_dict(), custom_ckpt)
    monkeypatch.setattr(CustomUNet3DSegmenter, "_build_network", lambda self: _DummyAtomicNet())

    custom_seg = get_segmenter(
        "custom_unet",
        device="cpu",
        checkpoint_path=custom_ckpt,
        roi_size=(16, 16, 16),
        sw_overlap=0.5,
        sw_batch_size=2,
        prob_threshold=0.6,
    )
    assert isinstance(custom_seg, BaseSegmenter)
    assert isinstance(custom_seg, CustomUNet3DSegmenter)
    assert custom_seg.is_loaded
    assert custom_seg.device == torch.device("cpu")
    assert custom_seg.checkpoint_path == custom_ckpt
    assert custom_seg.roi_size == (16, 16, 16)
    assert custom_seg.sw_overlap == 0.5
    assert custom_seg.sw_batch_size == 2
    assert custom_seg.prob_threshold == 0.6

    bundle_dir = tmp_path / "factory_bundles"
    weights_dir = bundle_dir / "custom_brats_bundle" / "models"
    weights_dir.mkdir(parents=True)
    torch.save(_DummyCompositeNet().state_dict(), weights_dir / "model.pt")
    monkeypatch.setattr(
        MONAISegResNetSegmenter, "_build_network", lambda self: _DummyCompositeNet()
    )

    monai_seg = get_segmenter(
        "monai_segresnet",
        device="cpu",
        bundle_dir=bundle_dir,
        bundle_name="custom_brats_bundle",
        roi_size=(20, 20, 16),
        sw_overlap=0.25,
        sw_batch_size=2,
        prob_threshold=0.4,
        download_if_missing=False,
    )
    assert isinstance(monai_seg, BaseSegmenter)
    assert isinstance(monai_seg, MONAISegResNetSegmenter)
    assert monai_seg.is_loaded
    assert monai_seg.device == torch.device("cpu")
    assert monai_seg.bundle_dir == bundle_dir
    assert monai_seg.bundle_name == "custom_brats_bundle"
    assert monai_seg.roi_size == (20, 20, 16)
    assert monai_seg.sw_overlap == 0.25
    assert monai_seg.sw_batch_size == 2
    assert monai_seg.prob_threshold == 0.4
    assert monai_seg.download_if_missing is False


def test_ac01_resolve_device_auto_priority_and_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Priority 1: cuda > mps > cpu
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")
    assert resolve_device("  AuTo  ") == torch.device("cuda")
    assert resolve_device("  CUDA:1 ") == torch.device("cuda:1")

    # Priority 2: mps when cuda unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("mps")
    assert resolve_device("  MpS\t") == torch.device("mps")

    # Priority 3: cpu when both accelerators unavailable
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("  CPU  ") == torch.device("cpu")


def test_ac01_resolve_device_unavailable_mps_and_cuda_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unavailable MPS raises InvalidDeviceError
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(InvalidDeviceError):
        resolve_device("mps")

    # Unavailable CUDA rejects both 'cuda' and 'cuda:0'
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(InvalidDeviceError):
        resolve_device("cuda")
    with pytest.raises(InvalidDeviceError):
        resolve_device("cuda:0")

    # Available CUDA validates index bounds and non-digit indices
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("cuda") == torch.device("cuda")
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    assert resolve_device("cuda:1") == torch.device("cuda:1")

    for bad_spec in ("cuda:2", "cuda:99", "cuda:", "cuda:-1", "cuda:abc", "cuda:0:1"):
        with pytest.raises(InvalidDeviceError):
            resolve_device(bad_spec)


def test_ac01_factory_invalid_device_raises(tmp_path: Path) -> None:
    with pytest.raises(InvalidDeviceError):
        get_segmenter("custom_unet", device="tpu", checkpoint_path=tmp_path / "missing.pth")

    with pytest.raises(InvalidDeviceError):
        get_segmenter(
            "monai_segresnet",
            device="tpu",
            bundle_dir=tmp_path / "empty_bundles",
            download_if_missing=False,
        )


# --- AC-02: Schema & JSON Contract ---


def test_ac02_json_contract_and_finite_fields_both_backends(tmp_path: Path) -> None:
    case_dir = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-JSON-0001", shape=(32, 32, 24), spacing=(1.0, 1.0, 1.0)
    )
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)

    expected_keys = {
        "case_id",
        "backend",
        "device",
        "volumes_ml",
        "enhancing_to_wt_ratio",
        "voxel_spacing_mm",
        "volume_shape",
        "peak_axial_slice",
        "inference_time_sec",
        "peak_memory_gb",
        "overlay_path",
    }

    for seg, expected_backend in (
        (custom_seg, "custom_unet"),
        (monai_seg, "monai_segresnet"),
    ):
        res = seg.predict(case_dir, save_overlay=False)
        assert isinstance(res, SegmentationResult)
        assert res.backend == expected_backend
        assert res.case_id == "BraTS-JSON-0001"
        assert res.device == "cpu"

        payload = res.model_dump_json()

        def _reject_non_finite_constant(token: str) -> None:
            raise AssertionError(f"Non-finite JSON constant emitted: {token}")

        parsed = json.loads(payload, parse_constant=_reject_non_finite_constant)
        assert set(parsed.keys()) == expected_keys
        assert set(parsed["volumes_ml"].keys()) == {"WT", "TC", "ET", "ED"}

        numeric_fields = [
            res.volumes_ml.WT,
            res.volumes_ml.TC,
            res.volumes_ml.ET,
            res.volumes_ml.ED,
            res.enhancing_to_wt_ratio,
            *res.voxel_spacing_mm,
            res.inference_time_sec,
            res.peak_memory_gb,
        ]
        assert all(math.isfinite(val) for val in numeric_fields)
        assert SegmentationResult.model_validate_json(payload) == res


def test_ac02_pydantic_rejects_invalid_values() -> None:
    valid_vols = TumorVolumesML(WT=10.0, TC=5.0, ET=2.0, ED=5.0)
    base_kwargs = {
        "case_id": "BraTS-VAL-001",
        "backend": "custom_unet",
        "device": "cpu",
        "volumes_ml": valid_vols,
        "enhancing_to_wt_ratio": 0.2,
        "voxel_spacing_mm": (1.0, 1.0, 1.0),
        "volume_shape": (32, 32, 24),
        "peak_axial_slice": 12,
        "inference_time_sec": 0.5,
        "peak_memory_gb": 0.25,
        "overlay_path": None,
    }

    # TumorVolumesML rejects negative, NaN, and +/-Inf
    for field in ("WT", "TC", "ET", "ED"):
        for bad_val in (-0.001, float("nan"), float("inf"), float("-inf")):
            kwargs = {"WT": 1.0, "TC": 1.0, "ET": 1.0, "ED": 0.0, field: bad_val}
            with pytest.raises(ValidationError):
                TumorVolumesML(**kwargs)

    # SegmentationResult rejects NaN/Inf/negative scalar floats
    for field in ("enhancing_to_wt_ratio", "inference_time_sec", "peak_memory_gb"):
        for bad_val in (-1.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValidationError):
                SegmentationResult(**{**base_kwargs, field: bad_val})

    # Negative peak_axial_slice rejected
    with pytest.raises(ValidationError):
        SegmentationResult(**{**base_kwargs, "peak_axial_slice": -1})

    # Non-positive / non-finite voxel_spacing_mm rejected
    for bad_spacing in (
        (0.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, float("nan")),
        (float("inf"), 1.0, 1.0),
    ):
        with pytest.raises(ValidationError):
            SegmentationResult(**{**base_kwargs, "voxel_spacing_mm": bad_spacing})

    # Non-positive volume_shape rejected
    for bad_shape in ((0, 32, 24), (32, -1, 24), (32, 32, 0)):
        with pytest.raises(ValidationError):
            SegmentationResult(**{**base_kwargs, "volume_shape": bad_shape})

    # Invalid backend literal rejected
    with pytest.raises(ValidationError):
        SegmentationResult(**{**base_kwargs, "backend": "invalid_model"})

    # Frozen immutability check
    ok = SegmentationResult(**base_kwargs)
    with pytest.raises(ValidationError):
        ok.case_id = "mutated"  # type: ignore[misc]


# --- AC-03: Optional GT Tolerance & Input Validation ---


def test_ac03_optional_seg_present_and_absent(tmp_path: Path) -> None:
    case_without_seg = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-OPT-NOSEG", shape=(32, 32, 24), spacing=(1.0, 1.0, 1.0)
    )
    case_with_seg = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-OPT-WITHSEG", shape=(32, 32, 24), spacing=(1.0, 1.0, 1.0)
    )
    seg_img = nib.Nifti1Image(np.ones((32, 32, 24), dtype=np.uint8), np.eye(4))
    nib.save(seg_img, str(case_with_seg / "BraTS-OPT-WITHSEG-seg.nii.gz"))

    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)

    for seg in (custom_seg, monai_seg):
        b_no = seg.predict_with_masks(case_without_seg)
        b_yes = seg.predict_with_masks(case_with_seg)
        assert b_no.result.volumes_ml == b_yes.result.volumes_ml
        assert b_no.result.peak_axial_slice == b_yes.result.peak_axial_slice
        assert np.array_equal(b_no.masks.wt, b_yes.masks.wt)
        assert np.array_equal(b_no.masks.tc, b_yes.masks.tc)
        assert np.array_equal(b_no.masks.et, b_yes.masks.et)


@pytest.mark.parametrize("missing_mod", ["t1n", "t1c", "t2w", "t2f"])
def test_ac03_missing_each_modality_both_backends(tmp_path: Path, missing_mod: str) -> None:
    case_dir = _write_synthetic_brats_case(
        tmp_path, case_id=f"case_omit_{missing_mod}", omit_modality=missing_mod
    )
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)

    with pytest.raises(CaseNotFoundError):
        custom_seg.predict(case_dir)
    with pytest.raises(CaseNotFoundError):
        monai_seg.predict(case_dir)


def test_ac03_empty_dir_and_file_as_path(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_case_dir"
    empty_dir.mkdir()
    regular_file = tmp_path / "not_a_directory.txt"
    regular_file.write_text("placeholder", encoding="utf-8")

    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)

    for bad_path in (empty_dir, regular_file):
        with pytest.raises(CaseNotFoundError):
            custom_seg.predict(bad_path)
        with pytest.raises(CaseNotFoundError):
            monai_seg.predict(bad_path)


def test_ac03_monai_shape_mismatch_and_2d_4d_nifti_edge_cases(tmp_path: Path) -> None:
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)

    mismatched = _write_synthetic_brats_case(
        tmp_path, case_id="monai_bad_shape", mismatch_modality="t1c"
    )
    with pytest.raises(ModalityShapeMismatchError):
        monai_seg.predict(mismatched)

    # 2D NIfTI edge case -> read_nifti_geometry and adapter predict must reject with ValueError
    nifti_2d = tmp_path / "slice_2d.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((16, 16), dtype=np.float32), np.eye(4)), str(nifti_2d))
    with pytest.raises(ValueError):
        read_nifti_geometry(nifti_2d)

    case_2d = _write_synthetic_brats_case(tmp_path, case_id="case_has_2d")
    nib.save(
        nib.Nifti1Image(np.zeros((32, 32), dtype=np.float32), np.eye(4)),
        str(case_2d / "case_has_2d-t2w.nii.gz"),
    )
    with pytest.raises(ValueError):
        custom_seg.predict(case_2d)
    with pytest.raises(ValueError):
        monai_seg.predict(case_2d)

    # 4D NIfTI edge case -> read_nifti_geometry reads first 3 spatial dims and zooms
    nifti_4d = tmp_path / "vol_4d.nii.gz"
    affine_4d = np.diag([1.0, 1.5, 2.0, 1.0])
    img_4d = nib.Nifti1Image(np.zeros((16, 14, 12, 2), dtype=np.float32), affine_4d)
    nib.save(img_4d, str(nifti_4d))
    shape_4d, spacing_4d = read_nifti_geometry(nifti_4d)
    assert shape_4d == (16, 14, 12)
    assert spacing_4d == (1.0, 1.5, 2.0)


# --- AC-04: Volumetric Math, Geometry, and Edge-Case Guards ---


def test_ac04_slice1_exact_contract_and_integer_masks() -> None:
    wt = np.zeros((8, 8, 8), dtype=bool)
    wt[1:3, 1:3, 4] = True  # 4 voxels * (1.0 * 1.0 * 2.0 / 1000) = 0.008 mL
    vols = compute_volumes_ml(wt, wt, np.zeros_like(wt), (1.0, 1.0, 2.0))
    assert vols.WT == 0.008
    assert vols.TC == 0.008
    assert vols.ET == 0.0
    assert vols.ED == 0.0
    assert compute_enhancing_to_wt_ratio(vols) == 0.0
    assert find_peak_axial_slice(wt) == 4

    # Integer 0/1 masks match boolean masks identically
    wt_int = wt.astype(np.uint8)
    tc_int = wt.astype(np.int32)
    et_int = np.zeros((8, 8, 8), dtype=np.int64)
    vols_int = compute_volumes_ml(wt_int, tc_int, et_int, (1.0, 1.0, 2.0))
    assert vols_int == vols
    assert find_peak_axial_slice(wt_int) == 4


def test_ac04_validation_errors_peak_ties_odd_even_depth_and_geometry(tmp_path: Path) -> None:
    valid_mask = np.zeros((6, 6, 6), dtype=bool)

    # Non-positive spacing rejected
    for bad_spacing in ((0.0, 1.0, 1.0), (1.0, -0.5, 1.0), (1.0, 1.0, 0.0)):
        with pytest.raises(ValueError):
            compute_volumes_ml(valid_mask, valid_mask, valid_mask, bad_spacing)

    # Mismatched mask shapes rejected
    other_mask = np.zeros((6, 6, 5), dtype=bool)
    with pytest.raises(ValueError):
        compute_volumes_ml(valid_mask, other_mask, valid_mask, (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        compute_region_dice(valid_mask, other_mask)

    # Non-3D masks rejected
    mask_2d = np.zeros((6, 6), dtype=bool)
    mask_4d = np.zeros((1, 6, 6, 6), dtype=bool)
    for bad_mask in (mask_2d, mask_4d):
        with pytest.raises(ValueError):
            compute_volumes_ml(bad_mask, bad_mask, bad_mask, (1.0, 1.0, 1.0))
        with pytest.raises(ValueError):
            find_peak_axial_slice(bad_mask)

    # Peak-slice ties return first argmax index deterministically
    tie_mask = np.zeros((8, 8, 8), dtype=bool)
    tie_mask[1:3, 1:3, 2] = True  # 4 voxels
    tie_mask[1:3, 1:3, 5] = True  # 4 voxels
    assert find_peak_axial_slice(tie_mask) == 2

    # Empty WT fallback D // 2 for both odd and even depths
    assert find_peak_axial_slice(np.zeros((4, 4, 7), dtype=bool)) == 3
    assert find_peak_axial_slice(np.zeros((4, 4, 8), dtype=bool)) == 4

    # read_nifti_geometry exact shape & anisotropic spacing
    nifti_path = tmp_path / "aniso.nii.gz"
    affine = np.diag([0.75, 1.25, 2.5, 1.0])
    nib.save(nib.Nifti1Image(np.zeros((10, 12, 14), dtype=np.float32), affine), str(nifti_path))
    geom_shape, geom_spacing = read_nifti_geometry(nifti_path)
    assert geom_shape == (10, 12, 14)
    assert geom_spacing == (0.75, 1.25, 2.5)


# --- AC-05: Native-Grid Coordinate Alignment ---


def test_ac05_mask_dtypes_and_custom_uncrop_exact_coordinates(tmp_path: Path) -> None:
    shape = (32, 32, 24)
    case_dir = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-UNCROP-001", shape=shape, spacing=(1.0, 1.0, 1.0)
    )
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    bundle = custom_seg.predict_with_masks(case_dir)

    assert bundle.masks.wt.dtype == np.bool_
    assert bundle.masks.tc.dtype == np.bool_
    assert bundle.masks.et.dtype == np.bool_

    # Foreground bbox is [4:28, 4:28, 4:20]; _DummyAtomicNet sets:
    # ED (and WT) [2:10, 2:10, 4:8] -> native [6:14, 6:14, 8:12]
    # NCR (and TC) [2:6, 2:6, 4:8] -> native [6:10, 6:10, 8:12]
    # ET [2:4, 2:4, 4:6] -> native [6:8, 6:8, 8:10]
    expected_wt = np.zeros(shape, dtype=bool)
    expected_wt[6:14, 6:14, 8:12] = True
    expected_tc = np.zeros(shape, dtype=bool)
    expected_tc[6:10, 6:10, 8:12] = True
    expected_et = np.zeros(shape, dtype=bool)
    expected_et[6:8, 6:8, 8:10] = True

    assert np.array_equal(bundle.masks.wt, expected_wt)
    assert np.array_equal(bundle.masks.tc, expected_tc)
    assert np.array_equal(bundle.masks.et, expected_et)


def test_ac05_custom_all_zero_empty_foreground_fallback(tmp_path: Path) -> None:
    shape = (16, 16, 12)
    case_dir = _write_uniform_case(
        tmp_path, case_id="BraTS-ALLZERO-001", shape=shape, fill_value=0.0
    )
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path, roi_size=(16, 16, 12))
    bundle = custom_seg.predict_with_masks(case_dir)

    assert bundle.masks.wt.shape == shape
    assert bundle.masks.wt.dtype == np.bool_
    assert bundle.masks.tc.dtype == np.bool_
    assert bundle.masks.et.dtype == np.bool_
    # No cropping occurred (box_start=[0,0,0], box_end=shape), so _DummyAtomicNet maps directly
    expected_wt = np.zeros(shape, dtype=bool)
    expected_wt[2:10, 2:10, 4:8] = True
    assert np.array_equal(bundle.masks.wt, expected_wt)


def test_ac05_monai_ras_identity_and_anisotropic_spacing_inversion(tmp_path: Path) -> None:
    # 1. RAS identity affine (1mm isotropic) -> exact identity coordinate placement
    ras_shape = (32, 32, 24)
    ras_case = _write_synthetic_brats_case(
        tmp_path,
        case_id="BraTS-MONAI-RAS-001",
        shape=ras_shape,
        spacing=(1.0, 1.0, 1.0),
        lps_affine=False,
    )
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path, roi_size=(32, 32, 24))
    ras_bundle = monai_seg.predict_with_masks(ras_case)

    assert ras_bundle.masks.wt.dtype == np.bool_
    assert ras_bundle.masks.tc.dtype == np.bool_
    assert ras_bundle.masks.et.dtype == np.bool_

    expected_wt = np.zeros(ras_shape, dtype=bool)
    expected_wt[2:10, 2:6, 4:8] = True
    expected_tc = np.zeros(ras_shape, dtype=bool)
    expected_tc[2:6, 2:4, 4:8] = True
    expected_et = np.zeros(ras_shape, dtype=bool)
    expected_et[2:4, 2:4, 4:8] = True

    assert np.array_equal(ras_bundle.masks.wt, expected_wt)
    assert np.array_equal(ras_bundle.masks.tc, expected_tc)
    assert np.array_equal(ras_bundle.masks.et, expected_et)

    # 2. Anisotropic spacing (1.0, 1.5, 2.0) -> Spacingd resamples, Invertd restores exact native (H, W, D)
    aniso_shape = (24, 20, 16)
    aniso_spacing = (1.0, 1.5, 2.0)
    for lps in (False, True):
        aniso_case = _write_synthetic_brats_case(
            tmp_path,
            case_id=f"BraTS-MONAI-ANISO-{'LPS' if lps else 'RAS'}",
            shape=aniso_shape,
            spacing=aniso_spacing,
            lps_affine=lps,
        )
        aniso_bundle = monai_seg.predict_with_masks(aniso_case)
        assert aniso_bundle.masks.wt.shape == aniso_shape
        assert aniso_bundle.masks.tc.shape == aniso_shape
        assert aniso_bundle.masks.et.shape == aniso_shape
        assert aniso_bundle.masks.wt.dtype == np.bool_
        assert aniso_bundle.result.volume_shape == aniso_shape
        assert aniso_bundle.result.voxel_spacing_mm == aniso_spacing
        assert int(aniso_bundle.masks.wt.sum()) > 0
        assert aniso_bundle.result.volumes_ml.WT > 0.0


# --- AC-07: MONAI Bundle Cache & Failure Paths ---


def test_ac07_monai_cache_skips_download_when_weights_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir = tmp_path / "cached_bundles"
    models_dir = bundle_dir / "brats_mri_segmentation" / "models"
    models_dir.mkdir(parents=True)
    torch.save(_DummyCompositeNet().state_dict(), models_dir / "model.pt")

    download_called = False

    def _forbidden_download(*args, **kwargs):
        nonlocal download_called
        download_called = True
        raise AssertionError("monai_bundle_download must not be called when weights exist")

    monkeypatch.setattr("src.segmenters.monai_segresnet.monai_bundle_download", _forbidden_download)

    class _CachedMONAI(MONAISegResNetSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return _DummyCompositeNet()

    seg = _CachedMONAI(bundle_dir=bundle_dir, download_if_missing=True)
    seg.load_model("cpu")
    assert seg.is_loaded
    assert not download_called


def test_ac07_monai_corrupt_weights_and_mocked_download_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Corrupt model.pt -> WeightsLoadError and remains unloaded
    corrupt_dir = tmp_path / "corrupt_bundles"
    models_dir = corrupt_dir / "brats_mri_segmentation" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "model.pt").write_bytes(b"not-a-valid-pytorch-checkpoint")

    class _TestMONAI(MONAISegResNetSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return _DummyCompositeNet()

    seg_corrupt = _TestMONAI(bundle_dir=corrupt_dir, download_if_missing=False)
    with pytest.raises(WeightsLoadError):
        seg_corrupt.load_model("cpu")
    assert not seg_corrupt.is_loaded

    # 2. Mocked download raising RuntimeError -> wrapped as WeightsLoadError (no live network)
    def _failing_download(*args, **kwargs):
        raise RuntimeError("simulated offline network failure")

    monkeypatch.setattr("src.segmenters.monai_segresnet.monai_bundle_download", _failing_download)
    seg_dl_fail = _TestMONAI(bundle_dir=tmp_path / "missing_dl_fail", download_if_missing=True)
    with pytest.raises(WeightsLoadError, match="Failed to download"):
        seg_dl_fail.load_model("cpu")
    assert not seg_dl_fail.is_loaded

    # 3. Mocked download completes without creating model.pt -> WeightsLoadError
    monkeypatch.setattr("src.segmenters.monai_segresnet.monai_bundle_download", lambda *a, **k: None)
    seg_dl_empty = _TestMONAI(bundle_dir=tmp_path / "missing_dl_empty", download_if_missing=True)
    with pytest.raises(WeightsLoadError, match="weights were not found"):
        seg_dl_empty.load_model("cpu")
    assert not seg_dl_empty.is_loaded


# --- AC-08: Overlay Artifact & Headless Rendering ---


def test_ac08_monai_overlay_on_off_and_filename_format(tmp_path: Path) -> None:
    case_id = "BraTS-MONAI-OVL-001"
    case_dir = _write_synthetic_brats_case(
        tmp_path, case_id=case_id, shape=(32, 32, 24), spacing=(1.0, 1.0, 1.0)
    )
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)

    nested_out = tmp_path / "deep" / "nested" / "monai_overlays"
    assert not nested_out.exists()

    res_on = monai_seg.predict(case_dir, save_overlay=True, overlay_dir=nested_out)
    assert res_on.overlay_path is not None
    overlay_file = Path(res_on.overlay_path)
    assert nested_out.is_dir()
    assert overlay_file.is_file()
    assert overlay_file.name == f"{case_id}_monai_segresnet_peak_z{res_on.peak_axial_slice}.png"
    assert overlay_file.stat().st_size > 1000
    assert overlay_file.read_bytes()[:8] == _PNG_MAGIC

    res_off = monai_seg.predict(case_dir, save_overlay=False, overlay_dir=nested_out)
    assert res_off.overlay_path is None


def test_ac08_direct_render_headless_and_empty_tumor_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.segmenters.quantify as quantify_mod
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas_calls: list[object] = []
    real_canvas = FigureCanvasAgg

    def _spy_canvas(fig):
        canvas = real_canvas(fig)
        canvas_calls.append(canvas)
        return canvas

    monkeypatch.setattr(quantify_mod, "FigureCanvasAgg", _spy_canvas)
    assert not hasattr(quantify_mod, "plt")

    shape = (16, 16, 10)
    t1c = np.zeros(shape, dtype=np.float32)
    t2f = np.zeros(shape, dtype=np.float32)
    t1c[2:14, 2:14, :] = np.linspace(1.0, 100.0, 10, dtype=np.float32)
    t2f[3:13, 3:13, :] = 50.0  # constant nonzero slice tests hi <= lo guard

    # Empty tumor masks still produce a valid non-empty PNG and auto-create output dir
    empty_masks = SegmentationMasks(
        wt=np.zeros(shape, dtype=bool),
        tc=np.zeros(shape, dtype=bool),
        et=np.zeros(shape, dtype=bool),
    )
    empty_out = tmp_path / "auto_created_dir" / "empty_overlay.png"
    saved_empty = render_peak_slice_overlay(
        t1c_volume=t1c,
        t2f_volume=t2f,
        masks=empty_masks,
        peak_axial_slice=5,
        case_id="BraTS-EMPTY-OVL",
        backend="custom_unet",
        output_path=empty_out,
    )
    assert saved_empty == empty_out
    assert empty_out.is_file()
    assert empty_out.stat().st_size > 1000
    assert empty_out.read_bytes()[:8] == _PNG_MAGIC
    assert len(canvas_calls) == 1
    assert isinstance(canvas_calls[0], real_canvas)

    # Non-empty contours with all-zero input image also succeed headlessly
    wt = np.zeros(shape, dtype=bool)
    tc = np.zeros(shape, dtype=bool)
    et = np.zeros(shape, dtype=bool)
    wt[4:12, 4:12, 3] = True
    tc[5:10, 5:10, 3] = True
    et[6:8, 6:8, 3] = True
    contour_out = tmp_path / "auto_created_dir2" / "contours.png"
    render_peak_slice_overlay(
        t1c_volume=np.zeros(shape, dtype=np.float32),
        t2f_volume=np.zeros(shape, dtype=np.float32),
        masks=SegmentationMasks(wt=wt, tc=tc, et=et),
        peak_axial_slice=3,
        case_id="BraTS-CONTOUR-OVL",
        backend="monai_segresnet",
        output_path=contour_out,
    )
    assert contour_out.is_file()
    assert contour_out.stat().st_size > 1000
    assert contour_out.read_bytes()[:8] == _PNG_MAGIC
    assert len(canvas_calls) == 2

    # CustomUNet3DSegmenter filename format and missing nested directory creation
    case_dir = _write_synthetic_brats_case(tmp_path, case_id="BraTS-CUST-OVL")
    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    custom_nested = tmp_path / "nested_custom" / "sub"
    res_cust = custom_seg.predict(case_dir, save_overlay=True, overlay_dir=custom_nested)
    assert res_cust.overlay_path is not None
    cust_path = Path(res_cust.overlay_path)
    assert cust_path.name == f"BraTS-CUST-OVL_custom_unet_peak_z{res_cust.peak_axial_slice}.png"
    assert cust_path.read_bytes()[:8] == _PNG_MAGIC


# --- AC-09: Lifecycle, Timing, Memory, and Statelessness ---


def test_ac09_monai_unloaded_guards_and_failed_load_lifecycle(tmp_path: Path) -> None:
    case_dir = _write_synthetic_brats_case(tmp_path, case_id="BraTS-LIFE-001")
    monai_seg = MONAISegResNetSegmenter(
        bundle_dir=tmp_path / "missing_bundles", download_if_missing=False
    )
    assert not monai_seg.is_loaded

    with pytest.raises(ModelNotLoadedError):
        _ = monai_seg.device
    with pytest.raises(ModelNotLoadedError):
        monai_seg.parameter_count()
    with pytest.raises(ModelNotLoadedError):
        monai_seg.predict(case_dir)
    with pytest.raises(ModelNotLoadedError):
        monai_seg.predict_with_masks(case_dir)

    # Failed load_model leaves both adapters unloaded
    with pytest.raises(WeightsLoadError):
        monai_seg.load_model("cpu")
    assert not monai_seg.is_loaded

    custom_seg = CustomUNet3DSegmenter(checkpoint_path=tmp_path / "missing.pth")
    with pytest.raises(WeightsLoadError):
        custom_seg.load_model("cpu")
    assert not custom_seg.is_loaded


def test_ac09_timing_memory_and_stateless_predictions(tmp_path: Path) -> None:
    case_a = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-STATE-A", shape=(32, 32, 24), spacing=(1.0, 1.5, 2.0)
    )
    case_b = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-STATE-B", shape=(24, 24, 16), spacing=(2.0, 2.0, 2.0)
    )

    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path, roi_size=(16, 16, 12))
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path, roi_size=(24, 24, 16))

    for seg in (custom_seg, monai_seg):
        assert seg.parameter_count() == 1
        res_a1 = seg.predict(case_a)
        res_b = seg.predict(case_b)
        res_a2 = seg.predict(case_a)

        for res in (res_a1, res_b, res_a2):
            assert res.inference_time_sec >= 0.0
            assert res.peak_memory_gb > 0.0  # CPU RSS memory must be strictly positive

        assert res_a1.case_id == "BraTS-STATE-A"
        assert res_a1.volume_shape == (32, 32, 24)
        assert res_a1.voxel_spacing_mm == (1.0, 1.5, 2.0)

        assert res_b.case_id == "BraTS-STATE-B"
        assert res_b.volume_shape == (24, 24, 16)
        assert res_b.voxel_spacing_mm == (2.0, 2.0, 2.0)

        # Re-running Case A yields identical deterministic clinical outputs (stateless)
        assert res_a1.volumes_ml == res_a2.volumes_ml
        assert res_a1.enhancing_to_wt_ratio == res_a2.enhancing_to_wt_ratio
        assert res_a1.peak_axial_slice == res_a2.peak_axial_slice
        assert res_a1.volumes_ml != res_b.volumes_ml


# --- Adversarial Edge Cases ---


def test_adversarial_empty_null_and_non_string_inputs() -> None:
    for bad_backend in ("", None, 123, "CUSTOM_UNET"):
        with pytest.raises(UnsupportedBackendError):
            get_segmenter(bad_backend, device="cpu")  # type: ignore[arg-type]

    for bad_device in (None, "", "   ", 123, 0):
        with pytest.raises(InvalidDeviceError):
            resolve_device(bad_device)  # type: ignore[arg-type]


def test_adversarial_tiny_volume_and_d1_depth(tmp_path: Path) -> None:
    tiny_shape = (4, 4, 4)
    tiny_case = _write_uniform_case(
        tmp_path, case_id="BraTS-TINY-4x4x4", shape=tiny_shape, spacing=(1.0, 1.0, 1.0)
    )
    custom_tiny = _build_loaded_custom_unit_segmenter(
        tmp_path, net_cls=_DummySingleVoxelNet, roi_size=(4, 4, 4)
    )
    monai_tiny = _build_loaded_monai_unit_segmenter(
        tmp_path, net_cls=_DummySingleVoxelNet, roi_size=(4, 4, 4)
    )

    for seg in (custom_tiny, monai_tiny):
        b = seg.predict_with_masks(tiny_case)
        assert b.masks.wt.shape == tiny_shape
        assert b.masks.wt.dtype == np.bool_
        assert b.result.volume_shape == tiny_shape
        assert int(b.masks.wt.sum()) == 1
        assert abs(b.result.volumes_ml.WT - 0.001) < 1e-6

    # D=1 depth edge case: peak slice must be 0 for both empty and non-empty masks
    assert find_peak_axial_slice(np.zeros((8, 8, 1), dtype=bool)) == 0
    d1_nonempty = np.zeros((8, 8, 1), dtype=bool)
    d1_nonempty[2, 2, 0] = True
    assert find_peak_axial_slice(d1_nonempty) == 0

    d1_case = _write_uniform_case(
        tmp_path, case_id="BraTS-DEPTH1", shape=(8, 8, 1), spacing=(1.0, 1.0, 1.0)
    )
    custom_d1 = _build_loaded_custom_unit_segmenter(
        tmp_path, net_cls=_DummySingleVoxelNet, roi_size=(8, 8, 1)
    )
    b_d1 = custom_d1.predict_with_masks(d1_case, save_overlay=True, overlay_dir=tmp_path / "d1_ovl")
    assert b_d1.masks.wt.shape == (8, 8, 1)
    assert b_d1.result.peak_axial_slice == 0
    assert b_d1.result.overlay_path is not None
    assert Path(b_d1.result.overlay_path).read_bytes()[:8] == _PNG_MAGIC


def test_adversarial_corrupt_nifti_and_corrupt_pth(tmp_path: Path) -> None:
    # Corrupt .pth checkpoint raises WeightsLoadError and leaves adapter unloaded
    corrupt_pth = tmp_path / "corrupt_model.pth"
    corrupt_pth.write_bytes(b"\x00\xffcorrupt-checkpoint-bytes")

    class _UnitCustom(CustomUNet3DSegmenter):
        def _build_network(self) -> torch.nn.Module:
            return _DummyAtomicNet()

    seg_bad = _UnitCustom(checkpoint_path=corrupt_pth)
    with pytest.raises(WeightsLoadError):
        seg_bad.load_model("cpu")
    assert not seg_bad.is_loaded

    # Corrupt .nii.gz (invalid gzip stream) fails cleanly on both adapters
    corrupt_case = _write_synthetic_brats_case(tmp_path, case_id="BraTS-CORRUPT-GZ")
    (corrupt_case / "BraTS-CORRUPT-GZ-t1c.nii.gz").write_bytes(b"this is not valid gzip data")

    custom_seg = _build_loaded_custom_unit_segmenter(tmp_path)
    monai_seg = _build_loaded_monai_unit_segmenter(tmp_path)
    with pytest.raises((OSError, EOFError, nib.filebasedimages.ImageFileError)):
        custom_seg.predict(corrupt_case)
    with pytest.raises((OSError, EOFError, nib.filebasedimages.ImageFileError)):
        monai_seg.predict(corrupt_case)


def test_adversarial_all_negative_logits_empty_tumor(tmp_path: Path) -> None:
    shape = (24, 24, 15)  # odd depth -> D // 2 == 7
    case_dir = _write_synthetic_brats_case(
        tmp_path, case_id="BraTS-NEG-LOGITS", shape=shape, spacing=(1.0, 1.0, 1.0)
    )
    custom_empty = _build_loaded_custom_unit_segmenter(
        tmp_path, net_cls=_DummyEmptyNet, roi_size=(16, 16, 12)
    )
    monai_empty = _build_loaded_monai_unit_segmenter(
        tmp_path, net_cls=_DummyEmptyNet, roi_size=(24, 24, 16)
    )

    for seg in (custom_empty, monai_empty):
        overlay_dir = tmp_path / f"empty_ovl_{seg.backend_name}"
        bundle = seg.predict_with_masks(case_dir, save_overlay=True, overlay_dir=overlay_dir)
        res = bundle.result
        assert res.volumes_ml == TumorVolumesML(WT=0.0, TC=0.0, ET=0.0, ED=0.0)
        assert res.enhancing_to_wt_ratio == 0.0
        assert res.peak_axial_slice == shape[2] // 2
        assert not bundle.masks.wt.any()
        assert not bundle.masks.tc.any()
        assert not bundle.masks.et.any()
        assert res.overlay_path is not None
        assert Path(res.overlay_path).read_bytes()[:8] == _PNG_MAGIC
        assert SegmentationResult.model_validate_json(res.model_dump_json()) == res


# ---------------------------------------------------------------------------
# Real-Data Integration Parity Tests (AC-06, AC-07, AC-08)
# ---------------------------------------------------------------------------

_DATA_ROOT = Path("data/training_data1_v2")
_CUSTOM_CKPT = Path("src/model/brats_unet_mps.pth")
_MONAI_CKPT = Path("models/bundles/brats_mri_segmentation/models/model.pt")


@pytest.mark.integration
def test_integration_custom_unet_5_case_parity(tmp_path: Path) -> None:
    if not _DATA_ROOT.is_dir() or not _CUSTOM_CKPT.is_file():
        pytest.skip("BraTS dataset or Phase 1 checkpoint not available locally.")

    if "src/data" not in sys.path:
        sys.path.insert(0, "src/data")
    if "src/model" not in sys.path:
        sys.path.insert(0, "src/model")

    from monai.data import Dataset
    from monai.inferers import sliding_window_inference

    from src.data.dataset import PATCH_SIZE, build_data_list, get_val_transforms, split_holdout_data_list
    from src.inference.inference import (
        HOLDOUT_SEED,
        PROB_THRESHOLD,
        SW_BATCH_SIZE,
        SW_OVERLAP,
        VAL_FRACTION,
        dice_score,
        regions_from_label,
        regions_from_prediction,
    )
    from src.model.model import build_model

    _, val_list = split_holdout_data_list(
        build_data_list(_DATA_ROOT),
        val_fraction=VAL_FRACTION,
        seed=HOLDOUT_SEED,
    )
    subset = val_list[:5]

    seg = get_segmenter("custom_unet", device="auto", checkpoint_path=_CUSTOM_CKPT)
    # Run reference Phase 1 model on CPU (guaranteed portable across PyTorch builds)
    # which simultaneously validates accelerator-vs-CPU parity within 1e-4.
    ref_device = torch.device("cpu")
    ref_model = build_model().to(ref_device)
    ref_model.load_state_dict(torch.load(_CUSTOM_CKPT, map_location=ref_device, weights_only=True))
    ref_model.eval()
    ref_ds = Dataset(data=subset, transform=get_val_transforms())

    for idx, entry in enumerate(subset):
        case_dir = Path(entry["label"]).parent
        bundle = seg.predict_with_masks(case_dir, save_overlay=(idx == 0), overlay_dir=tmp_path)
        gt = nib.load(entry["label"]).get_fdata()
        assert bundle.masks.wt.shape == gt.shape

        adapter_wt = compute_region_dice(bundle.masks.wt, (gt == 1) | (gt == 2) | (gt == 3))
        adapter_tc = compute_region_dice(bundle.masks.tc, (gt == 1) | (gt == 3))
        adapter_et = compute_region_dice(bundle.masks.et, gt == 3)

        sample = ref_ds[idx]
        with torch.no_grad():
            logits = sliding_window_inference(
                inputs=sample["image"].unsqueeze(0).to(ref_device),
                roi_size=PATCH_SIZE,
                sw_batch_size=SW_BATCH_SIZE,
                predictor=ref_model,
                overlap=SW_OVERLAP,
            )
            pred_bin = (torch.sigmoid(logits) > PROB_THRESHOLD)[0]
        p_wt, p_tc, p_et = regions_from_prediction(pred_bin)
        g_wt, g_tc, g_et = regions_from_label(sample["label"])
        ref_wt = dice_score(p_wt, g_wt)
        ref_tc = dice_score(p_tc, g_tc)
        ref_et = dice_score(p_et, g_et)

        assert abs(adapter_wt - ref_wt) < 1e-4
        assert abs(adapter_tc - ref_tc) < 1e-4
        assert abs(adapter_et - ref_et) < 1e-4

        if idx == 0:
            assert bundle.result.overlay_path is not None
            assert Path(bundle.result.overlay_path).stat().st_size > 1000


@pytest.mark.integration
def test_integration_monai_segresnet_holdout_case(tmp_path: Path) -> None:
    if not _DATA_ROOT.is_dir() or not _MONAI_CKPT.is_file():
        pytest.skip("BraTS dataset or cached MONAI bundle not available locally.")

    if "src/data" not in sys.path:
        sys.path.insert(0, "src/data")

    from src.data.dataset import build_data_list, split_holdout_data_list

    _, val_list = split_holdout_data_list(
        build_data_list(_DATA_ROOT),
        val_fraction=0.2,
        seed=42,
    )
    entry = val_list[0]
    case_dir = Path(entry["label"]).parent

    seg = get_segmenter("monai_segresnet", device="auto", download_if_missing=False)
    bundle = seg.predict_with_masks(case_dir, save_overlay=True, overlay_dir=tmp_path)
    gt = nib.load(entry["label"]).get_fdata()

    assert bundle.masks.wt.shape == gt.shape
    wt_dice = compute_region_dice(bundle.masks.wt, (gt == 1) | (gt == 2) | (gt == 3))
    tc_dice = compute_region_dice(bundle.masks.tc, (gt == 1) | (gt == 3))
    et_dice = compute_region_dice(bundle.masks.et, gt == 3)
    assert wt_dice > 0.5 and tc_dice > 0.5 and et_dice > 0.5
    assert bundle.result.overlay_path is not None
    assert Path(bundle.result.overlay_path).stat().st_size > 1000
