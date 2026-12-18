"""Offline unit tests and optional real-data smoke tests for Layer 2 benchmarks."""

from __future__ import annotations

import csv
import http.server
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Optional

import nibabel as nib
import numpy as np
import pytest
import torch
from pydantic import ValidationError

from benchmarks import bench_hardware, bench_models, generate_report
from benchmarks.bench_hardware import (
    HardwareBenchmarkReport,
    HardwareCaseMetric,
    SystemProfile,
    VLMRunMetric,
    collect_system_profile,
    compute_mps_cuda_parity,
    probe_openai_vlm_stream,
    query_nvidia_smi_memory_gb,
    run_hardware_benchmark,
)
from benchmarks.bench_models import (
    MODEL_CSV_COLUMNS,
    ModelBenchmarkSummary,
    ModelCaseMetric,
    evaluate_case_against_gt,
    render_failure_comparison_overlay,
    run_model_benchmark,
    select_top_failure_cases,
)
from benchmarks.generate_report import (
    README_END_MARKER,
    README_START_MARKER,
    build_markdown_report,
    generate_report as run_generate_report,
    load_agent_summary,
    load_hardware_reports,
    load_model_rows,
    load_model_summary,
    update_readme_block,
)
from benchmarks.split_utils import (
    BenchmarkArtifactError,
    CaseRecord,
    GroundTruthNotFoundError,
    InsufficientCasesError,
    MetricStats,
    SplitConfigError,
    VLMEndpointError,
    discover_brats_cases,
    load_gt_region_masks,
    load_hardware_subset,
    load_validation_split,
    split_holdout_cases,
    summarize_metric,
)
from src.segmenters.base import (
    BackendName,
    BaseSegmenter,
    SegmentationBundle,
    SegmentationMasks,
    SegmentationResult,
    TumorVolumesML,
)
from src.segmenters.quantify import (
    compute_enhancing_to_wt_ratio,
    compute_volumes_ml,
    find_peak_axial_slice,
)

_WORKSPACE_TMP_ROOT = Path(__file__).resolve().parent.parent / ".tmp" / "test_benchmarks"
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


def _write_synthetic_case(
    root: Path,
    case_id: str,
    shape: tuple[int, int, int] = (16, 16, 12),
    spacing: tuple[float, float, float] = (1.0, 1.5, 2.0),
    include_seg: bool = True,
    seg_volume: Optional[np.ndarray] = None,
    zero_image: bool = False,
) -> Path:
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

    base_vol = np.zeros(shape, dtype=np.float32)
    if not zero_image:
        base_vol[3:13, 3:13, 2:10] = 100.0
    for idx, mod in enumerate(("t1n", "t1c", "t2w", "t2f")):
        vol = base_vol if zero_image else base_vol + float(idx * 10)
        nib.save(
            nib.Nifti1Image(vol, affine),
            str(case_dir / f"{case_id}-{mod}.nii.gz"),
        )

    if include_seg:
        if seg_volume is None:
            seg = np.zeros(shape, dtype=np.int16)
            seg[4:10, 4:10, 4:8] = 2  # ED
            seg[5:9, 5:9, 5:7] = 1    # NCR
            seg[6:8, 6:8, 5:7] = 3    # ET
        else:
            seg = seg_volume.astype(np.int16)
        nib.save(nib.Nifti1Image(seg, affine), str(case_dir / f"{case_id}-seg.nii.gz"))

    return case_dir


class _StubSegmenter(BaseSegmenter):
    """Deterministic lightweight segmenter stub for offline Layer 2 tests."""

    backend_name: ClassVar[BackendName] = "custom_unet"
    modality_order: ClassVar[tuple[str, str, str, str]] = ("t1n", "t1c", "t2w", "t2f")

    def __init__(
        self,
        backend: BackendName,
        device_str: str,
        param_count_value: int,
        mask_fn,
        latency_fn,
        call_log: list[tuple[str, str]],
        fail_on_case: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._instance_backend: BackendName = backend
        self._device_str = device_str
        self._param_count_value = param_count_value
        self._mask_fn = mask_fn
        self._latency_fn = latency_fn
        self._call_log = call_log
        self._fail_on_case = fail_on_case
        self._model = torch.nn.Linear(1, 1)
        self._device = torch.device("cpu")

    def load_model(self, device: str = "auto") -> None:
        self._device = torch.device("cpu")

    def parameter_count(self) -> int:
        return self._param_count_value

    def predict_with_masks(
        self,
        case_dir: Path,
        save_overlay: bool = False,
        overlay_dir: Optional[Path] = None,
    ) -> SegmentationBundle:
        case_id = Path(case_dir).name
        if self._fail_on_case is not None and case_id == self._fail_on_case:
            raise RuntimeError(f"Injected failure on {case_id}")
        self._call_log.append((case_id, self._instance_backend))
        t1c_img = nib.load(str(Path(case_dir) / f"{case_id}-t1c.nii.gz"))
        shape = tuple(int(x) for x in t1c_img.shape[:3])
        spacing = tuple(float(z) for z in t1c_img.header.get_zooms()[:3])
        masks = self._mask_fn(case_id, self._instance_backend, shape)
        vols = compute_volumes_ml(masks.wt, masks.tc, masks.et, spacing)
        latency = float(self._latency_fn(case_id, self._instance_backend, len(self._call_log)))
        result = SegmentationResult(
            case_id=case_id,
            backend=self._instance_backend,
            device=self._device_str,
            volumes_ml=vols,
            enhancing_to_wt_ratio=compute_enhancing_to_wt_ratio(vols),
            voxel_spacing_mm=spacing,
            volume_shape=shape,
            peak_axial_slice=find_peak_axial_slice(masks.wt),
            inference_time_sec=latency,
            peak_memory_gb=1.25 if self._instance_backend == "custom_unet" else 2.5,
            overlay_path=None,
        )
        return SegmentationBundle(result=result, masks=masks)


def _make_model_row(
    cid: str = "BraTS-GLI-00001-100",
    backend: BackendName = "custom_unet",
    et_dice: float = 0.75,
    **overrides: Any,
) -> ModelCaseMetric:
    base: dict[str, Any] = {
        "case_id": cid,
        "backend": backend,
        "device": "cpu",
        "params_millions": 4.8,
        "wt_dice": 0.9,
        "tc_dice": 0.8,
        "et_dice": et_dice,
        "pred_wt_ml": 10.0,
        "pred_tc_ml": 5.0,
        "pred_et_ml": 2.0,
        "pred_ed_ml": 5.0,
        "gt_wt_ml": 10.0,
        "gt_tc_ml": 5.0,
        "gt_et_ml": 2.0,
        "gt_ed_ml": 5.0,
        "abs_err_wt_ml": 0.0,
        "abs_err_tc_ml": 0.0,
        "abs_err_et_ml": 0.0,
        "abs_err_ed_ml": 0.0,
        "inference_time_sec": 1.0,
        "peak_memory_gb": 1.0,
        "peak_axial_slice": 5,
    }
    base.update(overrides)
    return ModelCaseMetric(**base)


def _make_hardware_report(
    profile_name: str,
    device: str,
    backend: BackendName,
    volumes_by_case: dict[str, dict[str, float]],
    slice_by_case: dict[str, int],
    with_vlm: bool = False,
) -> HardwareBenchmarkReport:
    cases: list[HardwareCaseMetric] = []
    for cid, vols in volumes_by_case.items():
        vlm = (
            VLMRunMetric(
                model_name="medgemma-2-e4b",
                endpoint_url="http://localhost:8080/v1/chat/completions",
                ttft_ms=120.0 if device == "mps" else 45.0,
                decode_tokens_per_sec=42.0 if device == "mps" else 130.0,
                prompt_tokens=100,
                completion_tokens=80,
                vlm_latency_sec=2.0 if device == "mps" else 0.7,
                response_preview="Summary",
            )
            if with_vlm
            else None
        )
        seg_lat = 4.0 if device == "mps" else 1.2
        cases.append(
            HardwareCaseMetric(
                case_id=cid,
                backend=backend,
                device=device,
                seg_latency_sec=seg_lat,
                seg_peak_memory_gb=2.1 if device == "mps" else 2.4,
                nvidia_smi_peak_gb=None if device == "mps" else 3.1,
                process_rss_gb=3.0,
                volumes_ml=vols,
                enhancing_to_wt_ratio=0.2,
                peak_axial_slice=slice_by_case[cid],
                vlm=vlm,
                end_to_end_sec=round(seg_lat + (vlm.vlm_latency_sec if vlm else 0.0), 4),
            )
        )

    return HardwareBenchmarkReport(
        timestamp_utc="2026-12-17T00:00:00+00:00",
        mode="full" if with_vlm else "seg-only",
        profile_name=profile_name,
        system=SystemProfile(
            profile_name=profile_name,
            hostname=f"{profile_name}-host",
            os_platform="test-os",
            cpu_model="test-cpu",
            total_ram_gb=24.0 if device == "mps" else 96.0,
            accelerator=device,
            gpu_name="M4 Pro" if device == "mps" else "RTX 5080",
            gpu_vram_total_gb=24.0 if device == "mps" else 16.0,
            pytorch_version="2.7.0",
            monai_version="1.5.2",
        ),
        backend=backend,
        device=device,
        subset_size=len(cases),
        seed=42,
        warmup_cases=1,
        vlm_model="medgemma-2-e4b" if with_vlm else None,
        vlm_endpoint="http://localhost:8080/v1/chat/completions" if with_vlm else None,
        aggregate_seg_latency_sec=summarize_metric([c.seg_latency_sec for c in cases]),
        aggregate_seg_peak_memory_gb=summarize_metric([c.seg_peak_memory_gb for c in cases]),
        aggregate_end_to_end_sec=summarize_metric([c.end_to_end_sec for c in cases]),
        aggregate_ttft_ms=summarize_metric([c.vlm.ttft_ms for c in cases if c.vlm]) if with_vlm else None,
        aggregate_tokens_per_sec=(
            summarize_metric([c.vlm.decode_tokens_per_sec for c in cases if c.vlm])
            if with_vlm
            else None
        ),
        cases=cases,
    )


def _dummy_seg_result(case_id: str = "BraTS-TEST") -> SegmentationResult:
    return SegmentationResult(
        case_id=case_id,
        backend="monai_segresnet",
        device="cpu",
        volumes_ml=TumorVolumesML(WT=10.0, TC=5.0, ET=2.0, ED=5.0),
        enhancing_to_wt_ratio=0.2,
        voxel_spacing_mm=(1.0, 1.0, 1.0),
        volume_shape=(16, 16, 12),
        peak_axial_slice=6,
        inference_time_sec=1.0,
        peak_memory_gb=1.0,
    )


# ---------------------------------------------------------------------------
# AC-01 & AC-02: Holdout Split Parity, GT Helpers, and Deterministic Subset
# ---------------------------------------------------------------------------


def test_ac01_holdout_split_exact_parity_with_phase1_dataset(tmp_path: Path) -> None:
    data_root = tmp_path / "brats"
    for i in range(25):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=True)

    discovered = discover_brats_cases(data_root=data_root, require_seg=True)
    train_cases, val_cases = split_holdout_cases(discovered, val_fraction=0.2, seed=42)
    assert len(train_cases) == 20
    assert len(val_cases) == 5

    # Input order invariance: reversed input must yield identical train/val splits
    rev_train, rev_val = split_holdout_cases(list(reversed(discovered)), val_fraction=0.2, seed=42)
    assert [c.case_id for c in rev_val] == [c.case_id for c in val_cases]
    assert [c.case_id for c in rev_train] == [c.case_id for c in train_cases]

    # Compare directly against Phase 1 src/data/dataset.py::split_holdout_data_list
    src_data_dir = str(Path(__file__).resolve().parent.parent / "src" / "data")
    added = src_data_dir not in sys.path
    if added:
        sys.path.insert(0, src_data_dir)
    try:
        from src.data.dataset import build_data_list, split_holdout_data_list

        p1_list = build_data_list(data_root)
        p1_train, p1_val = split_holdout_data_list(p1_list, val_fraction=0.2, seed=42)

        # Also verify exact parity at BraTS scale (1,351 cases -> 270 validation cases)
        brats_scale_records = [
            CaseRecord(case_id=f"BraTS-GLI-{i:05d}-100", case_dir=tmp_path / f"BraTS-GLI-{i:05d}-100")
            for i in range(1351)
        ]
        brats_scale_p1 = [
            {"label": str(tmp_path / f"BraTS-GLI-{i:05d}-100" / f"BraTS-GLI-{i:05d}-100-seg.nii.gz")}
            for i in range(1351)
        ]
        s_train, s_val = split_holdout_cases(brats_scale_records, val_fraction=0.2, seed=42)
        p1_s_train, p1_s_val = split_holdout_data_list(brats_scale_p1, val_fraction=0.2, seed=42)
    finally:
        if added and src_data_dir in sys.path:
            sys.path.remove(src_data_dir)

    assert [c.case_id for c in val_cases] == [Path(e["label"]).parent.name for e in p1_val]
    assert [c.case_id for c in train_cases] == [Path(e["label"]).parent.name for e in p1_train]
    assert len(s_val) == 270
    assert len(s_train) == 1081
    assert [c.case_id for c in s_val] == [Path(e["label"]).parent.name for e in p1_s_val]
    assert [c.case_id for c in s_train] == [Path(e["label"]).parent.name for e in p1_s_train]


def test_ac01_import_does_not_mutate_sys_path_or_import_phase1() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = (
        "import sys; "
        "from pathlib import Path; "
        "import src.segmenters.base; "
        "before = list(sys.path); "
        "import benchmarks.split_utils as su; "
        "cases = [su.CaseRecord(case_id=f'BraTS-{i:03d}', case_dir=Path(f'c{i}')) for i in range(5)]; "
        "su.split_holdout_cases(cases, val_fraction=0.2, seed=42); "
        "after = list(sys.path); "
        "assert before == after, f'sys.path mutated by split_utils: {before} != {after}'; "
        "assert not any('src/data' in p or 'src\\\\data' in p for p in after); "
        "assert 'src.data.dataset' not in sys.modules; "
        "assert 'data_loader' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolation check failed: {proc.stderr}"


def test_ac01_discover_and_split_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(SplitConfigError):
        discover_brats_cases(tmp_path / "does_not_exist")

    file_as_root = tmp_path / "not_a_dir.txt"
    file_as_root.write_text("hi", encoding="utf-8")
    with pytest.raises(SplitConfigError):
        discover_brats_cases(file_as_root)

    # Empty directory -> discover returns [], load_validation_split raises InsufficientCasesError
    empty_root = tmp_path / "empty_brats"
    empty_root.mkdir()
    assert discover_brats_cases(empty_root, require_seg=False) == []
    with pytest.raises(InsufficientCasesError):
        load_validation_split(empty_root, require_seg=False)

    # Hidden dirs/files and regular files inside data_root must be ignored
    mixed_root = tmp_path / "mixed_brats"
    mixed_root.mkdir()
    (mixed_root / ".hidden_dir").mkdir()
    (mixed_root / ".DS_Store").write_text("mac", encoding="utf-8")
    (mixed_root / "README.txt").write_text("notes", encoding="utf-8")
    _write_synthetic_case(mixed_root, "BraTS-GLI-00002-100", include_seg=True)
    _write_synthetic_case(mixed_root, "BraTS-GLI-00001-100", include_seg=True)
    discovered = discover_brats_cases(mixed_root, require_seg=True)
    assert [c.case_id for c in discovered] == ["BraTS-GLI-00001-100", "BraTS-GLI-00002-100"]

    # Case count boundaries: 0 and 1 raise InsufficientCasesError; 2 succeeds at extreme fractions
    case = CaseRecord(case_id="BraTS-GLI-00001-100", case_dir=tmp_path)
    with pytest.raises(InsufficientCasesError):
        split_holdout_cases([], val_fraction=0.2, seed=42)
    with pytest.raises(InsufficientCasesError):
        split_holdout_cases([case], val_fraction=0.2, seed=42)

    two = [
        CaseRecord(case_id="BraTS-GLI-00001-100", case_dir=tmp_path),
        CaseRecord(case_id="BraTS-GLI-00002-100", case_dir=tmp_path),
    ]
    tr_lo, va_lo = split_holdout_cases(two, val_fraction=0.01, seed=42)
    assert len(tr_lo) == 1 and len(va_lo) == 1
    tr_hi, va_hi = split_holdout_cases(two, val_fraction=0.99, seed=42)
    assert len(tr_hi) == 1 and len(va_hi) == 1

    for bad_frac in (0.0, 1.0, -0.1, 1.5, math.nan, math.inf, -math.inf, True, False, "0.2"):
        with pytest.raises(SplitConfigError):
            split_holdout_cases(two, val_fraction=bad_frac, seed=42)  # type: ignore[arg-type]

    for bad_seed in (True, False, 42.0, None, "42"):
        with pytest.raises(SplitConfigError):
            split_holdout_cases(two, val_fraction=0.2, seed=bad_seed)  # type: ignore[arg-type]

    no_seg_root = tmp_path / "no_seg"
    _write_synthetic_case(no_seg_root, "BraTS-GLI-00001-100", include_seg=False)
    with pytest.raises(GroundTruthNotFoundError):
        discover_brats_cases(no_seg_root, require_seg=True)


def test_ac01_load_gt_region_masks_and_summarize_metric_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(GroundTruthNotFoundError):
        load_gt_region_masks(tmp_path / "missing-seg.nii.gz")

    # Non-3D (2D) NIfTI -> ValueError
    bad_2d = tmp_path / "bad2d-seg.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8), dtype=np.int16), np.eye(4)), str(bad_2d))
    with pytest.raises(ValueError):
        load_gt_region_masks(bad_2d)

    # Exact BraTS label mapping {1: NCR, 2: ED, 3: ET}, float rounding (2.99 -> 3), unknown label 4 excluded
    labels = np.zeros((6, 6, 4), dtype=np.float32)
    labels[0, 0, 0] = 1.0   # NCR -> WT, TC
    labels[0, 1, 0] = 2.0   # ED  -> WT only
    labels[0, 2, 0] = 2.99  # rounds to 3 (ET) -> WT, TC, ET
    labels[0, 3, 0] = 4.0   # unknown -> excluded from WT, TC, ET
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    seg_path = tmp_path / "custom-seg.nii.gz"
    nib.save(nib.Nifti1Image(labels, affine), str(seg_path))

    masks, spacing = load_gt_region_masks(seg_path)
    assert spacing == (1.0, 2.0, 3.0)
    assert int(np.count_nonzero(masks.wt)) == 3
    assert int(np.count_nonzero(masks.tc)) == 2
    assert int(np.count_nonzero(masks.et)) == 1
    assert masks.et[0, 2, 0] and not masks.wt[0, 3, 0]

    # All-zero mask
    zero_path = tmp_path / "zero-seg.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((6, 6, 4), dtype=np.int16), affine), str(zero_path))
    z_masks, z_spacing = load_gt_region_masks(zero_path)
    assert z_spacing == (1.0, 2.0, 3.0)
    assert not np.any(z_masks.wt) and not np.any(z_masks.tc) and not np.any(z_masks.et)

    # summarize_metric edge cases
    with pytest.raises(ValueError):
        summarize_metric([])
    for bad_seq in ([1.0, math.nan], [1.0, math.inf], [1.0, -math.inf]):
        with pytest.raises(ValueError):
            summarize_metric(bad_seq)

    single = summarize_metric([5.0])
    assert single.mean == 5.0 and single.std == 0.0 and single.median == 5.0

    even = summarize_metric([1.0, 2.0, 3.0, 4.0])
    assert even.mean == 2.5 and even.median == 2.5
    assert math.isclose(even.std, round(math.sqrt(1.25), 6))

    # MetricStats direct Pydantic rejections
    for bad_kwargs in (
        {"mean": math.nan, "std": 0.0, "median": 0.0},
        {"mean": math.inf, "std": 0.0, "median": 0.0},
        {"mean": 1.0, "std": -0.01, "median": 1.0},
        {"mean": 1.0, "std": 0.0, "median": -math.inf},
    ):
        with pytest.raises(ValidationError):
            MetricStats(**bad_kwargs)


def test_ac02_deterministic_hardware_subset_and_bounds(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_noseg"
    for i in range(20):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)

    val_all = load_validation_split(data_root, val_fraction=0.25, seed=42, require_seg=False)
    assert len(val_all) == 5

    sub_a = load_hardware_subset(data_root, subset_size=3, val_fraction=0.25, seed=42)
    sub_b = load_hardware_subset(data_root, subset_size=3, val_fraction=0.25, seed=42)
    assert [c.case_id for c in sub_a] == [c.case_id for c in sub_b]
    assert [c.case_id for c in sub_a] == [c.case_id for c in val_all[:3]]

    # Exact upper boundary subset_size == len(val_all) succeeds
    sub_full = load_hardware_subset(data_root, subset_size=5, val_fraction=0.25, seed=42)
    assert [c.case_id for c in sub_full] == [c.case_id for c in val_all]

    for bad_size in (0, -3, True, False, 1.5, 6):
        with pytest.raises(InsufficientCasesError):
            load_hardware_subset(
                data_root,
                subset_size=bad_size,  # type: ignore[arg-type]
                val_fraction=0.25,
                seed=42,
            )

    with pytest.raises(GroundTruthNotFoundError):
        load_hardware_subset(data_root, subset_size=2, val_fraction=0.25, seed=42, require_seg=True)


# ---------------------------------------------------------------------------
# AC-03, AC-04, AC-05: Benchmark A, Resumability, Failure Overlays
# ---------------------------------------------------------------------------


def _build_deterministic_mask_fn(gt_by_case: dict[str, SegmentationMasks]):
    def _mask_fn(case_id: str, backend: BackendName, shape: tuple[int, int, int]) -> SegmentationMasks:
        gt = gt_by_case[case_id]
        if backend == "monai_segresnet":
            return gt
        et = gt.et.copy()
        idx_num = int(case_id.split("-")[2])
        if idx_num % 2 == 0:
            et[:] = False  # ET Dice = 0.0 -> delta_et_dice = +1.0
        else:
            coords = np.argwhere(et)
            for x, y, z in coords[: len(coords) // 2]:
                et[x, y, z] = False
        return SegmentationMasks(wt=gt.wt.copy(), tc=gt.tc.copy(), et=et)

    return _mask_fn


def test_ac03_evaluate_case_against_gt_metrics_and_empty_masks(tmp_path: Path) -> None:
    shape = (8, 8, 6)
    spacing = (1.0, 1.5, 2.0)  # 0.003 mL / voxel
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

    def _bundle_from_masks(cid: str, masks: SegmentationMasks) -> SegmentationBundle:
        vols = compute_volumes_ml(masks.wt, masks.tc, masks.et, spacing)
        res = SegmentationResult(
            case_id=cid,
            backend="custom_unet",
            device="cpu",
            volumes_ml=vols,
            enhancing_to_wt_ratio=compute_enhancing_to_wt_ratio(vols),
            voxel_spacing_mm=spacing,
            volume_shape=shape,
            peak_axial_slice=find_peak_axial_slice(masks.wt),
            inference_time_sec=0.4,
            peak_memory_gb=0.9,
        )
        return SegmentationBundle(result=res, masks=masks)

    # 1. Partial overlap + anisotropic voxel volume error verification
    gt_seg = np.zeros(shape, dtype=np.int16)
    gt_seg[0:4, 0:2, 0:1] = 2  # 8 ED voxels
    gt_seg[0:2, 0:2, 0:1] = 1  # 4 NCR voxels
    gt_seg[0:1, 0:2, 0:1] = 3  # 2 ET voxels -> WT=8, TC=4, ET=2, ED=4
    gt_path = tmp_path / "partial-seg.nii.gz"
    nib.save(nib.Nifti1Image(gt_seg, affine), str(gt_path))

    pred_wt = np.zeros(shape, dtype=bool)
    pred_wt[0:2, 0:2, 0:1] = True  # 4 voxels (overlap 4 with 8 -> Dice = 8/12 = 2/3)
    pred_tc = np.zeros(shape, dtype=bool)
    pred_tc[0:2, 0:2, 0:1] = True  # exact match (4/4 -> Dice = 1.0)
    pred_et = np.zeros(shape, dtype=bool)
    pred_et[5:6, 5:6, 0:1] = True  # disjoint (0 overlap -> Dice = 0.0)

    metric = evaluate_case_against_gt(
        _bundle_from_masks("C-PARTIAL", SegmentationMasks(wt=pred_wt, tc=pred_tc, et=pred_et)),
        gt_path,
        params_millions=4.81234,
    )
    assert math.isclose(metric.wt_dice, round(2.0 / 3.0, 6))
    assert metric.tc_dice == 1.0
    assert metric.et_dice == 0.0
    assert math.isclose(metric.gt_wt_ml, 8 * 0.003)
    assert math.isclose(metric.pred_wt_ml, 4 * 0.003)
    assert math.isclose(metric.abs_err_wt_ml, 4 * 0.003)
    assert metric.abs_err_tc_ml == 0.0
    assert math.isclose(metric.abs_err_et_ml, 1 * 0.003)
    assert math.isclose(metric.abs_err_ed_ml, 4 * 0.003)
    assert metric.params_millions == 4.8123

    # 2. Both pred and GT completely empty -> Dice=1.0, volumes=0.0, abs_err=0.0
    empty_seg_path = tmp_path / "empty-seg.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.int16), affine), str(empty_seg_path))
    empty_masks = SegmentationMasks(
        wt=np.zeros(shape, dtype=bool),
        tc=np.zeros(shape, dtype=bool),
        et=np.zeros(shape, dtype=bool),
    )
    m_empty = evaluate_case_against_gt(
        _bundle_from_masks("C-EMPTY", empty_masks),
        empty_seg_path,
        params_millions=4.8,
    )
    assert m_empty.wt_dice == 1.0 and m_empty.tc_dice == 1.0 and m_empty.et_dice == 1.0
    assert m_empty.gt_wt_ml == 0.0 and m_empty.pred_wt_ml == 0.0 and m_empty.abs_err_wt_ml == 0.0

    # 3. Empty GT + non-empty pred -> Dice=0.0, abs_err == pred_ml
    m_fp = evaluate_case_against_gt(
        _bundle_from_masks("C-FP", SegmentationMasks(wt=pred_wt, tc=pred_tc, et=pred_et)),
        empty_seg_path,
        params_millions=4.8,
    )
    assert m_fp.wt_dice == 0.0 and m_fp.tc_dice == 0.0 and m_fp.et_dice == 0.0
    assert math.isclose(m_fp.abs_err_wt_ml, m_fp.pred_wt_ml)

    # 4. Non-empty GT + empty pred -> Dice=0.0, abs_err == gt_ml
    m_fn = evaluate_case_against_gt(
        _bundle_from_masks("C-FN", empty_masks),
        gt_path,
        params_millions=4.8,
    )
    assert m_fn.wt_dice == 0.0 and m_fn.tc_dice == 0.0 and m_fn.et_dice == 0.0
    assert math.isclose(m_fn.abs_err_wt_ml, m_fn.gt_wt_ml)

    # 5. Shape mismatch -> ValueError; missing seg -> GroundTruthNotFoundError
    wrong_shape_path = tmp_path / "wrong-shape-seg.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), affine), str(wrong_shape_path))
    with pytest.raises(ValueError):
        evaluate_case_against_gt(_bundle_from_masks("C-MISMATCH", empty_masks), wrong_shape_path, 4.8)
    with pytest.raises(GroundTruthNotFoundError):
        evaluate_case_against_gt(_bundle_from_masks("C-MISS", empty_masks), tmp_path / "nope.nii.gz", 4.8)


def test_ac03_model_case_metric_schema_rejects_nan_inf_and_bounds() -> None:
    bad_cases: list[dict[str, Any]] = [
        {"wt_dice": -0.01},
        {"wt_dice": 1.01},
        {"tc_dice": math.nan},
        {"et_dice": math.inf},
        {"pred_wt_ml": -1.0},
        {"gt_et_ml": math.nan},
        {"abs_err_ed_ml": -0.1},
        {"inference_time_sec": math.inf},
        {"peak_memory_gb": -0.5},
        {"params_millions": math.nan},
        {"peak_axial_slice": -1},
        {"backend": "unknown_model"},
    ]
    for patch in bad_cases:
        with pytest.raises(ValidationError):
            _make_model_row(**patch)


def test_ac03_bench_models_sequential_release_and_config_errors(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_seq"
    gt_by_case: dict[str, SegmentationMasks] = {}
    for i in range(10):
        cid = f"BraTS-GLI-{i:05d}-100"
        cdir = _write_synthetic_case(data_root, cid, include_seg=True)
        gt_masks, _ = load_gt_region_masks(cdir / f"{cid}-seg.nii.gz")
        gt_by_case[cid] = gt_masks

    # Invalid configs
    with pytest.raises(ValueError):
        run_model_benchmark(data_root=data_root, backends=(), device="cpu")
    for bad_limit in (0, -2):
        with pytest.raises(InsufficientCasesError):
            run_model_benchmark(data_root=data_root, device="cpu", limit=bad_limit)

    # Track sequential execution & ensure previous segmenter was released BEFORE next is created
    created_instances: list[_StubSegmenter] = []
    call_log: list[tuple[str, str]] = []
    mask_fn = _build_deterministic_mask_fn(gt_by_case)

    def tracking_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        if created_instances:
            prev = created_instances[-1]
            assert prev._model is None and prev._device is None, (
                "Previous backend must be released before loading next backend"
            )
        seg = _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_800_000 if backend == "custom_unet" else 4_700_000,
            mask_fn=mask_fn,
            latency_fn=lambda cid, b, n: 0.5 if b == "custom_unet" else 1.5,
            call_log=call_log,
        )
        created_instances.append(seg)
        return seg

    out_csv = tmp_path / "out" / "model_comparison.csv"
    summary_json = tmp_path / "out" / "model_comparison_summary.json"
    failure_dir = tmp_path / "out" / "failure_cases"

    # Also test limit > len(val_cases) gracefully truncates
    rows, summary = run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet", "monai_segresnet"),
        device="cpu",
        val_fraction=0.2,  # 2 val cases
        seed=42,
        limit=999,
        output_csv=out_csv,
        summary_json=summary_json,
        failure_dir=failure_dir,
        top_k_failures=0,
        resume=False,
        segmenter_factory=tracking_factory,
    )

    assert len(rows) == 4
    assert summary.num_cases == 2
    assert len(created_instances) == 2
    assert all(inst._model is None and inst._device is None for inst in created_instances)
    # Backend 1 finished all cases before backend 2 began
    backends_order = [b for _, b in call_log]
    assert backends_order == ["custom_unet", "custom_unet", "monai_segresnet", "monai_segresnet"]

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == MODEL_CSV_COLUMNS
        assert len(list(reader)) == 4
    parsed = ModelBenchmarkSummary.model_validate_json(summary_json.read_text(encoding="utf-8"))
    assert len(parsed.backends) == 2

    # Exception mid-run must STILL release segmenter via finally
    val_cases = load_validation_split(data_root, val_fraction=0.2, seed=42, require_seg=True)
    failing_instances: list[_StubSegmenter] = []

    def failing_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        seg = _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_800_000,
            mask_fn=mask_fn,
            latency_fn=lambda cid, b, n: 0.5,
            call_log=[],
            fail_on_case=val_cases[0].case_id,
        )
        failing_instances.append(seg)
        return seg

    with pytest.raises(RuntimeError, match="Injected failure"):
        run_model_benchmark(
            data_root=data_root,
            backends=("custom_unet",),
            device="cpu",
            val_fraction=0.2,
            seed=42,
            output_csv=tmp_path / "fail.csv",
            summary_json=tmp_path / "fail.json",
            top_k_failures=0,
            segmenter_factory=failing_factory,
        )
    assert len(failing_instances) == 1
    assert failing_instances[0]._model is None and failing_instances[0]._device is None


def test_ac04_resume_skips_completed_deduplicates_and_handles_edge_csvs(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_resume"
    gt_by_case: dict[str, SegmentationMasks] = {}
    for i in range(15):
        cid = f"BraTS-GLI-{i:05d}-100"
        cdir = _write_synthetic_case(data_root, cid, include_seg=True)
        gt_masks, _ = load_gt_region_masks(cdir / f"{cid}-seg.nii.gz")
        gt_by_case[cid] = gt_masks

    mask_fn = _build_deterministic_mask_fn(gt_by_case)
    call_log: list[tuple[str, str]] = []

    def stub_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        return _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_800_000 if backend == "custom_unet" else 4_700_000,
            mask_fn=mask_fn,
            latency_fn=lambda cid, b, n: 0.5,
            call_log=call_log,
        )

    out_csv = tmp_path / "out" / "model_comparison.csv"
    summary_json = tmp_path / "out" / "summary.json"
    failure_dir = tmp_path / "out" / "failures"

    # Initial complete run (3 val cases * 2 backends = 6 rows)
    rows, _ = run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet", "monai_segresnet"),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=out_csv,
        summary_json=summary_json,
        failure_dir=failure_dir,
        top_k_failures=2,
        resume=False,
        segmenter_factory=stub_factory,
    )
    assert len(rows) == 6

    # 1. Partial CSV + duplicate row + out-of-scope extra case row
    extra_row = _make_model_row(cid="BraTS-UNRELATED-99999-100", backend="custom_unet")
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        for r in (rows[0], rows[0], rows[1], extra_row):
            writer.writerow(r.model_dump(mode="json"))

    resume_calls: list[tuple[str, str]] = []

    def resume_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        return _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_800_000,
            mask_fn=mask_fn,
            latency_fn=lambda cid, b, n: 0.5,
            call_log=resume_calls,
        )

    resumed_rows, resumed_summary = run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet", "monai_segresnet"),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=out_csv,
        summary_json=summary_json,
        failure_dir=failure_dir,
        top_k_failures=0,
        resume=True,
        segmenter_factory=resume_factory,
    )
    assert len(resumed_rows) == 6
    assert resumed_summary.num_cases == 3
    assert all(r.case_id != "BraTS-UNRELATED-99999-100" for r in resumed_rows)
    assert len(resume_calls) == 4
    assert (rows[0].case_id, rows[0].backend) not in resume_calls
    assert (rows[1].case_id, rows[1].backend) not in resume_calls

    # 2. Fully completed CSV + resume=True -> segmenter_factory is NEVER called!
    def forbid_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        raise AssertionError("segmenter_factory must not be called when all cases are already complete")

    full_resumed_rows, full_resumed_summary = run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet", "monai_segresnet"),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=out_csv,
        summary_json=summary_json,
        failure_dir=failure_dir,
        top_k_failures=0,
        resume=True,
        segmenter_factory=forbid_factory,
    )
    assert len(full_resumed_rows) == 6
    assert full_resumed_summary.num_cases == 3

    # 3. Empty 0-byte CSV + resume=True -> runs cleanly
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    empty_calls: list[tuple[str, str]] = []
    run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet",),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=empty_csv,
        summary_json=summary_json,
        top_k_failures=0,
        resume=True,
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b, "cpu", 4_800_000, mask_fn, lambda *_: 0.5, empty_calls
        ),
    )
    assert len(empty_calls) == 3

    # 4. Header-only CSV + resume=True -> runs cleanly
    header_csv = tmp_path / "header_only.csv"
    header_csv.write_text(",".join(MODEL_CSV_COLUMNS) + "\n", encoding="utf-8")
    header_calls: list[tuple[str, str]] = []
    run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet",),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=header_csv,
        summary_json=summary_json,
        top_k_failures=0,
        resume=True,
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b, "cpu", 4_800_000, mask_fn, lambda *_: 0.5, header_calls
        ),
    )
    assert len(header_calls) == 3

    # 5. Corrupted CSV row + resume=True -> raises ValidationError
    corrupt_csv = tmp_path / "corrupt.csv"
    bad_dict = rows[0].model_dump(mode="json")
    bad_dict["wt_dice"] = "nan"
    with corrupt_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(bad_dict)

    with pytest.raises(ValidationError):
        run_model_benchmark(
            data_root=data_root,
            backends=("custom_unet",),
            device="cpu",
            val_fraction=0.2,
            seed=42,
            output_csv=corrupt_csv,
            summary_json=summary_json,
            top_k_failures=0,
            resume=True,
            segmenter_factory=stub_factory,
        )

    # 6. resume=False overwrites stale CSV cleanly
    stale_csv = tmp_path / "stale.csv"
    with stale_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(extra_row.model_dump(mode="json"))

    overwrite_calls: list[tuple[str, str]] = []
    run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet",),
        device="cpu",
        val_fraction=0.2,
        seed=42,
        output_csv=stale_csv,
        summary_json=summary_json,
        top_k_failures=0,
        resume=False,
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b, "cpu", 4_800_000, mask_fn, lambda *_: 0.5, overwrite_calls
        ),
    )
    assert len(overwrite_calls) == 3
    with stale_csv.open("r", encoding="utf-8", newline="") as fh:
        disk_ids = [r["case_id"] for r in csv.DictReader(fh)]
    assert "BraTS-UNRELATED-99999-100" not in disk_ids and len(disk_ids) == 3


def test_ac05_select_top_failure_cases_ranking_and_tiebreak() -> None:
    assert select_top_failure_cases([], top_k=5) == []
    assert select_top_failure_cases([_make_model_row("C1", "custom_unet", 0.5)], top_k=5) == []

    rows = [
        _make_model_row("BraTS-B", "custom_unet", 0.2),
        _make_model_row("BraTS-B", "monai_segresnet", 0.7),   # delta = +0.5
        _make_model_row("BraTS-A", "custom_unet", 0.3),
        _make_model_row("BraTS-A", "monai_segresnet", 0.8),   # delta = +0.5 (tie -> A before B)
        _make_model_row("BraTS-C", "custom_unet", 0.1),
        _make_model_row("BraTS-C", "monai_segresnet", 0.9),   # delta = +0.8 (rank 1)
        _make_model_row("BraTS-NEG", "custom_unet", 0.9),
        _make_model_row("BraTS-NEG", "monai_segresnet", 0.4), # delta = -0.5 (rank 4)
        _make_model_row("BraTS-ONLY", "custom_unet", 0.0),    # ignored (only one backend)
    ]

    assert select_top_failure_cases(rows, top_k=0) == []
    assert select_top_failure_cases(rows, top_k=-2) == []

    ranked_all = select_top_failure_cases(rows, top_k=10)
    assert [item[0] for item in ranked_all] == ["BraTS-C", "BraTS-A", "BraTS-B", "BraTS-NEG"]
    assert ranked_all[-1][3] == -0.5

    ranked_top2 = select_top_failure_cases(rows, top_k=2)
    assert [item[0] for item in ranked_top2] == ["BraTS-C", "BraTS-A"]


def test_ac05_render_failure_comparison_overlay_headless_and_degenerate_masks(tmp_path: Path) -> None:
    shape = (16, 16, 10)
    # 1. Standard non-empty case
    case_dir = _write_synthetic_case(tmp_path, "BraTS-STD", shape=shape, include_seg=True)
    seg_path = case_dir / "BraTS-STD-seg.nii.gz"
    gt_masks, _ = load_gt_region_masks(seg_path)
    out_std = render_failure_comparison_overlay(
        case_dir=case_dir,
        seg_path=seg_path,
        unet_masks=gt_masks,
        segresnet_masks=gt_masks,
        case_id="BraTS-STD",
        unet_et_dice=0.4,
        segresnet_et_dice=0.9,
        output_path=tmp_path / "overlays" / "std.png",
    )
    assert out_std.is_file() and out_std.read_bytes().startswith(_PNG_MAGIC)

    # 2. All-zero empty masks + all-zero MRI slice (degenerate contour & slice fallback)
    empty_case_dir = _write_synthetic_case(
        tmp_path,
        "BraTS-ZERO",
        shape=shape,
        include_seg=True,
        seg_volume=np.zeros(shape, dtype=np.int16),
        zero_image=True,
    )
    empty_masks = SegmentationMasks(
        wt=np.zeros(shape, dtype=bool),
        tc=np.zeros(shape, dtype=bool),
        et=np.zeros(shape, dtype=bool),
    )
    out_zero = render_failure_comparison_overlay(
        case_dir=empty_case_dir,
        seg_path=empty_case_dir / "BraTS-ZERO-seg.nii.gz",
        unet_masks=empty_masks,
        segresnet_masks=empty_masks,
        case_id="BraTS-ZERO",
        unet_et_dice=1.0,
        segresnet_et_dice=1.0,
        output_path=tmp_path / "overlays" / "zero.png",
    )
    assert out_zero.is_file() and out_zero.read_bytes().startswith(_PNG_MAGIC)

    # 3. All-True uniform masks (no < 0.5 boundary pixels -> must skip contour cleanly)
    full_masks = SegmentationMasks(
        wt=np.ones(shape, dtype=bool),
        tc=np.ones(shape, dtype=bool),
        et=np.ones(shape, dtype=bool),
    )
    out_full = render_failure_comparison_overlay(
        case_dir=case_dir,
        seg_path=seg_path,
        unet_masks=full_masks,
        segresnet_masks=full_masks,
        case_id="BraTS-STD",
        unet_et_dice=0.1,
        segresnet_et_dice=0.2,
        output_path=tmp_path / "overlays" / "full.png",
    )
    assert out_full.is_file() and out_full.read_bytes().startswith(_PNG_MAGIC)

    # 4. Missing seg or missing t1c raises cleanly
    with pytest.raises(GroundTruthNotFoundError):
        render_failure_comparison_overlay(
            case_dir=case_dir,
            seg_path=tmp_path / "missing-seg.nii.gz",
            unet_masks=gt_masks,
            segresnet_masks=gt_masks,
            case_id="BraTS-STD",
            unet_et_dice=0.5,
            segresnet_et_dice=0.5,
            output_path=tmp_path / "overlays" / "miss_seg.png",
        )
    with pytest.raises(FileNotFoundError):
        render_failure_comparison_overlay(
            case_dir=tmp_path / "missing_case_dir",
            seg_path=seg_path,
            unet_masks=gt_masks,
            segresnet_masks=gt_masks,
            case_id="BraTS-STD",
            unet_et_dice=0.5,
            segresnet_et_dice=0.5,
            output_path=tmp_path / "overlays" / "miss_t1c.png",
        )


# ---------------------------------------------------------------------------
# AC-06, AC-07, AC-08: Benchmark B (seg-only, full SSE VLM, MPS-vs-CUDA parity)
# ---------------------------------------------------------------------------


def test_ac06_bench_hardware_seg_only_warmup_exclusion_and_bounds(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_hw"
    for i in range(15):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)

    # Config error paths
    for bad_profile in ("", "   "):
        with pytest.raises(ValueError):
            run_hardware_benchmark(profile_name=bad_profile, data_root=data_root, device="cpu")
    with pytest.raises(ValueError):
        run_hardware_benchmark(
            profile_name="m4", data_root=data_root, device="cpu", mode="invalid"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        run_hardware_benchmark(profile_name="m4", data_root=data_root, device="cpu", warmup_cases=-1)

    call_log: list[tuple[str, str]] = []
    latencies = [99.0, 88.0, 1.0, 2.0, 3.0]  # first 2 are warmup and must be excluded

    def hw_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        return _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_700_000,
            mask_fn=lambda cid, b, shape: SegmentationMasks(
                wt=np.ones(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            latency_fn=lambda cid, b, call_num: latencies[call_num - 1],
            call_log=call_log,
        )

    out_json = tmp_path / "hardware_m4_pro.json"
    report = run_hardware_benchmark(
        profile_name="m4_pro",
        data_root=data_root,
        backend="monai_segresnet",
        device="cpu",
        mode="seg-only",
        subset_size=3,
        val_fraction=0.2,
        seed=42,
        warmup_cases=2,
        output_json=out_json,
        segmenter_factory=hw_factory,
    )

    assert len(call_log) == 5  # 2 warmup + 3 measured
    assert len(report.cases) == 3
    assert report.aggregate_seg_latency_sec.mean == 2.0
    assert report.aggregate_seg_latency_sec.median == 2.0
    assert report.aggregate_ttft_ms is None
    assert report.aggregate_tokens_per_sec is None
    assert all(
        c.vlm is None
        and c.nvidia_smi_peak_gb is None
        and c.process_rss_gb >= 0.0
        and set(c.volumes_ml.keys()) == {"WT", "TC", "ET", "ED"}
        for c in report.cases
    )

    loaded = HardwareBenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert loaded.profile_name == "m4_pro" and loaded.mode == "seg-only"

    # warmup_cases=0 -> exact subset_size calls
    zero_calls: list[tuple[str, str]] = []
    rep_zero = run_hardware_benchmark(
        profile_name="m4_zero",
        data_root=data_root,
        device="cpu",
        subset_size=2,
        val_fraction=0.2,
        warmup_cases=0,
        output_json=tmp_path / "zero_warm.json",
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b,
            "cpu",
            4_700_000,
            lambda cid, b, shape: SegmentationMasks(
                wt=np.zeros(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            lambda *_: 1.0,
            zero_calls,
        ),
    )
    assert len(zero_calls) == 2 and len(rep_zero.cases) == 2

    # warmup_cases > subset_size wraps modulo len(cases) without IndexError
    wrap_calls: list[tuple[str, str]] = []
    rep_wrap = run_hardware_benchmark(
        profile_name="m4_wrap",
        data_root=data_root,
        device="cpu",
        subset_size=2,
        val_fraction=0.2,
        warmup_cases=5,
        output_json=tmp_path / "wrap_warm.json",
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b,
            "cpu",
            4_700_000,
            lambda cid, b, shape: SegmentationMasks(
                wt=np.zeros(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            lambda *_: 1.0,
            wrap_calls,
        ),
    )
    assert len(wrap_calls) == 7 and len(rep_wrap.cases) == 2


def test_ac06_system_profile_and_nvidia_smi_telemetry_mocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. CPU profile
    cpu_prof = collect_system_profile("cpu_node", "cpu")
    assert cpu_prof.accelerator == "cpu"
    assert cpu_prof.gpu_name is None and cpu_prof.gpu_vram_total_gb is None
    assert cpu_prof.total_ram_gb >= 0.0
    assert cpu_prof.pytorch_version == str(torch.__version__)

    # 2. Mocked MPS profile
    monkeypatch.setattr(bench_hardware, "resolve_device", lambda _: torch.device("mps"))
    mps_prof = collect_system_profile("m4_pro", "mps")
    assert mps_prof.accelerator == "mps"
    assert mps_prof.gpu_name is not None and "Apple Silicon" in mps_prof.gpu_name
    assert mps_prof.gpu_vram_total_gb == mps_prof.total_ram_gb

    # 3. Mocked CUDA profile
    monkeypatch.setattr(bench_hardware, "resolve_device", lambda _: torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(total_memory=16 * (1024**3)),
    )
    cuda_prof = collect_system_profile("rtx5080", "cuda")
    assert cuda_prof.accelerator == "cuda:0"
    assert cuda_prof.gpu_name == "NVIDIA GeForce RTX 5080"
    assert cuda_prof.gpu_vram_total_gb == 16.0

    # 4. query_nvidia_smi_memory_gb mocked subprocess branches
    def _raise_fnf(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not installed")

    monkeypatch.setattr(bench_hardware.subprocess, "run", _raise_fnf)
    assert query_nvidia_smi_memory_gb() is None

    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=3.0)

    monkeypatch.setattr(bench_hardware.subprocess, "run", _raise_timeout)
    assert query_nvidia_smi_memory_gb() is None

    monkeypatch.setattr(
        bench_hardware.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=""),
    )
    assert query_nvidia_smi_memory_gb() is None

    monkeypatch.setattr(
        bench_hardware.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="N/A\n[Not Supported]\n"),
    )
    assert query_nvidia_smi_memory_gb() is None

    monkeypatch.setattr(
        bench_hardware.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="1024\n2048\n"),
    )
    assert query_nvidia_smi_memory_gb() == 2.0

    monkeypatch.setattr(
        bench_hardware.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="N/A\n512\n"),
    )
    assert query_nvidia_smi_memory_gb() == 0.5

    # 5. CUDA path in run_hardware_benchmark records nvidia_smi_peak_gb
    data_root = tmp_path / "brats_cuda_mock"
    for i in range(6):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)
    monkeypatch.setattr(bench_hardware, "query_nvidia_smi_memory_gb", lambda: 3.5)
    report_cuda = run_hardware_benchmark(
        profile_name="rtx5080",
        data_root=data_root,
        device="cuda",
        mode="seg-only",
        subset_size=1,
        val_fraction=0.2,
        warmup_cases=0,
        output_json=tmp_path / "cuda_mock.json",
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b,
            "cuda:0",
            4_700_000,
            lambda cid, b, shape: SegmentationMasks(
                wt=np.zeros(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            lambda *_: 0.8,
            [],
        ),
    )
    assert report_cuda.cases[0].nvidia_smi_peak_gb == 3.5


class _DaemonThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True


class _MockOpenAISSEHandler(http.server.BaseHTTPRequestHandler):
    behavior: ClassVar[str] = "ok_usage"
    captured_requests: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            parsed_body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            parsed_body = None

        self.captured_requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": parsed_body,
            }
        )

        if self.behavior.startswith("http_"):
            code = int(self.behavior.split("_", 1)[1])
            self.send_response(code)
            self.end_headers()
            self.wfile.write(f"http error {code}".encode("utf-8"))
            return

        if self.behavior == "timeout":
            time.sleep(0.3)
            try:
                self.send_response(200)
                self.end_headers()
            except OSError:
                pass
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        if self.behavior == "malformed_json":
            self.wfile.write(b"data: {not-valid-json}\n\n")
            self.wfile.flush()
            return

        if self.behavior == "non_dict_json":
            self.wfile.write(b"data: [1, 2, 3]\n\n")
            self.wfile.flush()
            return

        if self.behavior == "plain_text":
            self.wfile.write(b"hello world without sse data prefix\n")
            self.wfile.flush()
            return

        if self.behavior == "empty":
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if self.behavior == "ok_timings":
            self.wfile.write(b": keep-alive comment\n\n")
            chunk1 = {"choices": [{"delta": {"reasoning_content": "Thinking... "}}]}
            chunk2 = {"choices": [{"delta": {"content": "ET is 2.0 mL."}}]}
            timings = {"choices": [], "timings": {"prompt_n": 30, "predicted_n": 12}}
            for item in (chunk1, chunk2, timings):
                self.wfile.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if self.behavior == "ok_chunk_fallback_long":
            long_piece = "A" * 150
            for piece in (long_piece, long_piece):
                chunk = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        # Default: ok_usage
        tokens = ["Whole ", "tumor ", "burden ", "is ", "12.5 mL."]
        for tok in tokens:
            time.sleep(0.005)
            chunk = {"choices": [{"delta": {"content": tok}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()

        usage_chunk = {
            "choices": [],
            "usage": {"prompt_tokens": 42, "completion_tokens": len(tokens)},
        }
        self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def test_ac07_vlm_stream_request_contract_usage_timings_and_preview(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_vlm"
    for i in range(10):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)

    _MockOpenAISSEHandler.captured_requests = []
    _MockOpenAISSEHandler.behavior = "ok_usage"
    server = _DaemonThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAISSEHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Request payload, headers, and URL normalization (trailing slash + already-qualified)
        seg_res = _dummy_seg_result()
        m_auth = probe_openai_vlm_stream(
            endpoint_url=f"http://127.0.0.1:{port}/v1/",
            model="medgemma-2-e4b",
            seg_result=seg_res,
            timeout_sec=5.0,
            api_key="secret-token",
            max_tokens=128,
        )
        req1 = _MockOpenAISSEHandler.captured_requests[-1]
        assert req1["path"] == "/v1/chat/completions"
        assert req1["authorization"] == "Bearer secret-token"
        assert req1["body"]["temperature"] == 0.0
        assert req1["body"]["stream"] is True
        assert req1["body"]["model"] == "medgemma-2-e4b"
        assert req1["body"]["max_tokens"] == 128
        assert m_auth.prompt_tokens == 42 and m_auth.completion_tokens == 5

        # Already ends with /chat/completions -> must not duplicate suffix; no api_key -> no Authorization
        _ = probe_openai_vlm_stream(
            endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="medgemma-2-e4b",
            seg_result=seg_res,
            timeout_sec=5.0,
            api_key=None,
        )
        req2 = _MockOpenAISSEHandler.captured_requests[-1]
        assert req2["path"] == "/v1/chat/completions"
        assert req2["authorization"] is None

        # 2. llama.cpp timings fallback + reasoning_content + SSE comment line
        _MockOpenAISSEHandler.behavior = "ok_timings"
        m_timings = probe_openai_vlm_stream(
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model="medgemma-2-e4b",
            seg_result=seg_res,
            timeout_sec=5.0,
        )
        assert m_timings.prompt_tokens == 30 and m_timings.completion_tokens == 12
        assert "Thinking..." in m_timings.response_preview and "ET is 2.0 mL." in m_timings.response_preview

        # 3. Chunk-count fallback + 240-char response_preview truncation
        _MockOpenAISSEHandler.behavior = "ok_chunk_fallback_long"
        m_long = probe_openai_vlm_stream(
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model="medgemma-2-e4b",
            seg_result=seg_res,
            timeout_sec=5.0,
        )
        assert m_long.prompt_tokens is None and m_long.completion_tokens == 2
        assert len(m_long.response_preview) == 240

        # 4. End-to-end run_hardware_benchmark in full mode
        _MockOpenAISSEHandler.behavior = "ok_usage"
        call_log: list[tuple[str, str]] = []
        report = run_hardware_benchmark(
            profile_name="rtx5080",
            data_root=data_root,
            backend="monai_segresnet",
            device="cpu",
            mode="full",
            subset_size=2,
            val_fraction=0.2,
            warmup_cases=0,
            output_json=tmp_path / "hardware_rtx5080.json",
            vlm_endpoint=f"http://127.0.0.1:{port}/v1",
            vlm_model="medgemma-2-e4b",
            segmenter_factory=lambda b, device="auto": _StubSegmenter(
                b,
                "cpu",
                4_700_000,
                lambda cid, b, shape: SegmentationMasks(
                    wt=np.ones(shape, dtype=bool),
                    tc=np.zeros(shape, dtype=bool),
                    et=np.zeros(shape, dtype=bool),
                ),
                lambda *_: 1.25,
                call_log,
            ),
        )
        assert report.mode == "full" and report.vlm_model == "medgemma-2-e4b"
        assert report.aggregate_ttft_ms is not None and report.aggregate_ttft_ms.mean >= 0.0
        assert (
            report.aggregate_tokens_per_sec is not None
            and report.aggregate_tokens_per_sec.mean > 0.0
        )
        for c in report.cases:
            assert c.vlm is not None
            assert math.isclose(c.end_to_end_sec, round(c.seg_latency_sec + c.vlm.vlm_latency_sec, 4))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_ac07_vlm_error_paths_and_timeouts(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_vlm_err"
    for i in range(6):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)

    # Missing either or both required flags in full mode
    for ep, mdl in ((None, None), ("http://127.0.0.1:8080/v1", None), (None, "medgemma")):
        with pytest.raises(VLMEndpointError):
            run_hardware_benchmark(
                profile_name="rtx5080",
                data_root=data_root,
                device="cpu",
                mode="full",
                subset_size=1,
                val_fraction=0.2,
                warmup_cases=0,
                vlm_endpoint=ep,
                vlm_model=mdl,
            )

    seg_res = _dummy_seg_result()
    with pytest.raises(VLMEndpointError):
        probe_openai_vlm_stream("   ", "medgemma", seg_res)
    with pytest.raises(VLMEndpointError):
        probe_openai_vlm_stream("http://127.0.0.1:8080/v1", "   ", seg_res)

    server = _DaemonThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAISSEHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{port}/v1"

    try:
        for bad_mode in (
            "http_400",
            "http_401",
            "http_404",
            "http_500",
            "http_503",
            "malformed_json",
            "non_dict_json",
            "plain_text",
            "empty",
        ):
            _MockOpenAISSEHandler.behavior = bad_mode
            with pytest.raises(VLMEndpointError):
                probe_openai_vlm_stream(endpoint, "medgemma-2-e4b", seg_res, timeout_sec=5.0)

        # Timeout path: server sleeps 0.3s, client times out at 0.05s
        _MockOpenAISSEHandler.behavior = "timeout"
        with pytest.raises(VLMEndpointError):
            probe_openai_vlm_stream(endpoint, "medgemma-2-e4b", seg_res, timeout_sec=0.05)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Unreachable endpoint on a freshly closed loopback port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
    with pytest.raises(VLMEndpointError):
        probe_openai_vlm_stream(
            f"http://127.0.0.1:{closed_port}/v1",
            "medgemma-2-e4b",
            seg_res,
            timeout_sec=1.0,
        )


def test_ac07_full_mode_injectable_vlm_runner_and_warmup_exclusion(tmp_path: Path) -> None:
    data_root = tmp_path / "brats_vlm_hook"
    for i in range(10):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=False)

    vlm_calls: list[str] = []

    def injected_vlm(seg_res: SegmentationResult) -> VLMRunMetric:
        vlm_calls.append(seg_res.case_id)
        is_warmup = len(vlm_calls) == 1
        return VLMRunMetric(
            model_name="layer3-medgemma",
            endpoint_url="http://local-layer3/v1/chat/completions",
            ttft_ms=9999.0 if is_warmup else 50.0,
            decode_tokens_per_sec=1.0 if is_warmup else 100.0,
            prompt_tokens=64,
            completion_tokens=40,
            vlm_latency_sec=99.0 if is_warmup else 0.5,
            response_preview="Injected Layer 3 report",
        )

    report = run_hardware_benchmark(
        profile_name="layer3_hook",
        data_root=data_root,
        backend="monai_segresnet",
        device="cpu",
        mode="full",
        subset_size=2,
        val_fraction=0.2,
        warmup_cases=1,
        output_json=tmp_path / "hook.json",
        segmenter_factory=lambda b, device="auto": _StubSegmenter(
            b,
            "cpu",
            4_700_000,
            lambda cid, b, shape: SegmentationMasks(
                wt=np.zeros(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            lambda *_: 1.0,
            [],
        ),
        vlm_runner=injected_vlm,
    )

    assert len(vlm_calls) == 3  # 1 warmup + 2 measured
    assert len(report.cases) == 2
    assert report.vlm_model == "layer3-medgemma"
    assert report.vlm_endpoint == "http://local-layer3/v1/chat/completions"
    assert report.aggregate_ttft_ms is not None and report.aggregate_ttft_ms.mean == 50.0
    assert report.aggregate_tokens_per_sec is not None and report.aggregate_tokens_per_sec.mean == 100.0
    assert report.aggregate_end_to_end_sec.mean == 1.5


def test_ac08_mps_vs_cuda_parity_boundaries_and_errors() -> None:
    rep_mps = _make_hardware_report(
        "m4_pro",
        "mps",
        "monai_segresnet",
        {
            "C1": {"WT": 50.00, "TC": 20.00, "ET": 10.00, "ED": 30.00},
            "C2": {"WT": 80.10, "TC": 30.00, "ET": 15.00, "ED": 50.10},
        },
        {"C1": 70, "C2": 82},
    )
    rep_cuda_ok = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {
            "C1": {"WT": 50.05, "TC": 20.02, "ET": 10.00, "ED": 30.03},
            "C2": {"WT": 80.00, "TC": 29.95, "ET": 15.05, "ED": 50.05},
        },
        {"C1": 70, "C2": 82},
    )

    parity_ok = compute_mps_cuda_parity(rep_mps, rep_cuda_ok, tolerance_ml=0.25)
    assert parity_ok.compared_cases == 2
    assert parity_ok.within_tolerance is True
    assert parity_ok.peak_slice_exact_match_rate == 1.0
    assert math.isclose(parity_ok.max_abs_volume_diff_ml["WT"], 0.1)
    assert math.isclose(parity_ok.mean_abs_volume_diff_ml["WT"], 0.075)

    # Exact tolerance boundary: diff == 0.25 passes; diff == 0.250001 fails
    rep_cuda_exact = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {"C1": {"WT": 50.25, "TC": 20.00, "ET": 10.00, "ED": 30.25}},
        {"C1": 70},
    )
    p_exact = compute_mps_cuda_parity(rep_mps, rep_cuda_exact, tolerance_ml=0.25)
    assert p_exact.compared_cases == 1 and p_exact.within_tolerance is True

    rep_cuda_over = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {"C1": {"WT": 50.250001, "TC": 20.00, "ET": 10.00, "ED": 30.00}},
        {"C1": 70},
    )
    p_over = compute_mps_cuda_parity(rep_mps, rep_cuda_over, tolerance_ml=0.25)
    assert p_over.within_tolerance is False

    # Partial overlap + failing parity + 50% slice match
    rep_cuda_bad = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {
            "C1": {"WT": 55.00, "TC": 20.00, "ET": 10.00, "ED": 35.00},
            "C2": {"WT": 80.10, "TC": 30.00, "ET": 15.00, "ED": 50.10},
            "C3": {"WT": 10.00, "TC": 5.00, "ET": 2.00, "ED": 5.00},
        },
        {"C1": 71, "C2": 82, "C3": 50},
    )
    parity_bad = compute_mps_cuda_parity(rep_mps, rep_cuda_bad, tolerance_ml=0.25)
    assert parity_bad.compared_cases == 2
    assert parity_bad.within_tolerance is False
    assert parity_bad.peak_slice_exact_match_rate == 0.5

    # Disjoint case sets -> compared_cases == 0, within_tolerance is False
    rep_disjoint = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {"C99": {"WT": 10.0, "TC": 5.0, "ET": 2.0, "ED": 5.0}},
        {"C99": 40},
    )
    p_disjoint = compute_mps_cuda_parity(rep_mps, rep_disjoint, tolerance_ml=0.25)
    assert p_disjoint.compared_cases == 0
    assert p_disjoint.within_tolerance is False
    assert p_disjoint.peak_slice_exact_match_rate == 0.0
    assert all(v == 0.0 for v in p_disjoint.max_abs_volume_diff_ml.values())

    # Missing region key in volumes_ml defaults to 0.0
    rep_missing_ed = _make_hardware_report(
        "rtx5080",
        "cuda",
        "monai_segresnet",
        {"C1": {"WT": 50.00, "TC": 20.00, "ET": 10.00}},
        {"C1": 70},
    )
    p_missing_ed = compute_mps_cuda_parity(rep_mps, rep_missing_ed, tolerance_ml=0.25)
    assert math.isclose(p_missing_ed.max_abs_volume_diff_ml["ED"], 30.0)
    assert p_missing_ed.within_tolerance is False

    # Backend mismatch -> ValueError
    rep_other_backend = _make_hardware_report(
        "rtx5080",
        "cuda",
        "custom_unet",
        {"C1": {"WT": 50.0, "TC": 20.0, "ET": 10.0, "ED": 30.0}},
        {"C1": 70},
    )
    with pytest.raises(ValueError):
        compute_mps_cuda_parity(rep_mps, rep_other_backend)

    # Invalid tolerance_ml values (<= 0, NaN, Inf) -> ValueError (ValidationError subclasses ValueError)
    for bad_tol in (0.0, -0.25, math.nan, math.inf):
        with pytest.raises(ValueError):
            compute_mps_cuda_parity(rep_mps, rep_cuda_ok, tolerance_ml=bad_tol)


# ---------------------------------------------------------------------------
# AC-09 & AC-10: Report Generator, README Marker Sync, and CLI Exit Codes
# ---------------------------------------------------------------------------


def test_ac09_generate_report_partial_combinations_and_parity_filtering(tmp_path: Path) -> None:
    # 1. Empty dir & missing dir -> BenchmarkArtifactError
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    with pytest.raises(BenchmarkArtifactError):
        run_generate_report(results_dir=empty_dir, output_path=tmp_path / "out.md")
    with pytest.raises(BenchmarkArtifactError):
        run_generate_report(results_dir=tmp_path / "no_such_dir", output_path=tmp_path / "out.md")

    # Empty {} agent_eval_summary.json as sole artifact -> BenchmarkArtifactError
    empty_agent_dir = tmp_path / "empty_agent"
    empty_agent_dir.mkdir()
    (empty_agent_dir / "agent_eval_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        run_generate_report(results_dir=empty_agent_dir, output_path=tmp_path / "out.md")

    # 2. model_comparison.csv ONLY
    csv_only_dir = tmp_path / "csv_only"
    csv_only_dir.mkdir()
    row_u = _make_model_row("C1", "custom_unet", et_dice=0.63)
    row_s = _make_model_row("C1", "monai_segresnet", et_dice=0.85)
    with (csv_only_dir / "model_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(row_u.model_dump(mode="json"))
        writer.writerow(row_s.model_dump(mode="json"))
    md_csv = run_generate_report(
        results_dir=csv_only_dir,
        output_path=tmp_path / "csv_only.md",
        update_readme=False,
        readme_path=tmp_path / "nonexistent_readme.md",  # must not be touched or required
    ).read_text(encoding="utf-8")
    assert "Benchmark A: 3D Segmentation Model Comparison" in md_csv
    assert "Top Failure Cases" in md_csv
    assert "Benchmark B" not in md_csv

    # 3. model_comparison_summary.json ONLY
    sum_only_dir = tmp_path / "summary_only"
    sum_only_dir.mkdir()
    summary_obj = ModelBenchmarkSummary(
        timestamp_utc="2026-12-17T00:00:00+00:00",
        data_root="data/training_data1_v2",
        seed=42,
        val_fraction=0.2,
        num_cases=1,
        backends=bench_models.build_backend_summaries([row_u, row_s]),
        failure_cases=[
            bench_models.FailureCaseRecord(
                rank=1,
                case_id="C1",
                unet_et_dice=0.63,
                segresnet_et_dice=0.85,
                delta_et_dice=0.22,
                peak_axial_slice=5,
                overlay_path="results/failure_cases/rank1_C1.png",
            )
        ],
    )
    (sum_only_dir / "model_comparison_summary.json").write_text(
        summary_obj.model_dump_json(indent=2), encoding="utf-8"
    )
    md_sum = run_generate_report(
        results_dir=sum_only_dir, output_path=tmp_path / "sum_only.md"
    ).read_text(encoding="utf-8")
    assert "results/failure_cases/rank1_C1.png" in md_sum

    # 4. Single hardware JSON ONLY (seg-only -> em-dash VLM cells) + README untouched by default
    partial_dir = tmp_path / "partial_results"
    partial_dir.mkdir()
    rep_mps = _make_hardware_report(
        "m4_pro",
        "mps",
        "monai_segresnet",
        {"C1": {"WT": 50.0, "TC": 20.0, "ET": 10.0, "ED": 30.0}},
        {"C1": 70},
        with_vlm=False,
    )
    (partial_dir / "hardware_m4_pro.json").write_text(
        rep_mps.model_dump_json(indent=2), encoding="utf-8"
    )
    readme_file = tmp_path / "README.md"
    original_readme = "# Project\n\nExisting documentation.\n"
    readme_file.write_text(original_readme, encoding="utf-8")
    md_hw = run_generate_report(
        results_dir=partial_dir,
        output_path=tmp_path / "partial_report.md",
        update_readme=False,
        readme_path=readme_file,
    ).read_text(encoding="utf-8")
    assert "Benchmark B: Cross-Hardware Systems Profiling" in md_hw
    assert "| — | — | — |" in md_hw
    assert "Cross-Accelerator Numerical Parity" not in md_hw
    assert readme_file.read_text(encoding="utf-8") == original_readme

    # 5. Same-accelerator pair (cuda:0 vs cuda:1) -> parity table skipped
    rep_c0 = _make_hardware_report(
        "gpu0", "cuda:0", "monai_segresnet",
        {"C1": {"WT": 50.0, "TC": 20.0, "ET": 10.0, "ED": 30.0}}, {"C1": 70},
    )
    rep_c1 = _make_hardware_report(
        "gpu1", "cuda:1", "monai_segresnet",
        {"C1": {"WT": 50.0, "TC": 20.0, "ET": 10.0, "ED": 30.0}}, {"C1": 70},
    )
    same_acc_md = build_markdown_report(hardware_reports=[rep_c0, rep_c1])
    assert "Cross-Accelerator Numerical Parity" not in same_acc_md

    # 6. agent_eval_summary.json ONLY (float, int, str, list, dict formatting)
    agent_dir = tmp_path / "agent_only"
    agent_dir.mkdir()
    (agent_dir / "agent_eval_summary.json").write_text(
        json.dumps(
            {
                "tool_call_accuracy_pct": 98.75,
                "cases_evaluated": 25,
                "status": "pass",
                "tags": ["medgemma", "layer3"],
                "breakdown": {"wt": 1.0},
            }
        ),
        encoding="utf-8",
    )
    md_agent = run_generate_report(
        results_dir=agent_dir, output_path=tmp_path / "agent_only.md"
    ).read_text(encoding="utf-8")
    assert "Layer 3: MedGemma 2 Agent Evaluation Summary" in md_agent
    assert "98.7500" in md_agent and '`["medgemma", "layer3"]`' in md_agent

    # 7. Full artifact bundle with both PASS and FAIL cross-accelerator parity
    full_dir = tmp_path / "full_results"
    full_dir.mkdir()
    shutil.copy(csv_only_dir / "model_comparison.csv", full_dir / "model_comparison.csv")
    rep_cuda_pass = _make_hardware_report(
        "rtx5080_pass",
        "cuda",
        "monai_segresnet",
        {"C1": {"WT": 50.02, "TC": 20.01, "ET": 10.00, "ED": 30.01}},
        {"C1": 70},
        with_vlm=True,
    )
    rep_cuda_fail = _make_hardware_report(
        "rtx5080_fail",
        "cuda",
        "monai_segresnet",
        {"C1": {"WT": 55.00, "TC": 20.00, "ET": 10.00, "ED": 35.00}},
        {"C1": 71},
        with_vlm=False,
    )
    (full_dir / "hardware_m4_pro.json").write_text(rep_mps.model_dump_json(indent=2), encoding="utf-8")
    (full_dir / "hardware_rtx5080_pass.json").write_text(
        rep_cuda_pass.model_dump_json(indent=2), encoding="utf-8"
    )
    (full_dir / "hardware_rtx5080_fail.json").write_text(
        rep_cuda_fail.model_dump_json(indent=2), encoding="utf-8"
    )
    (full_dir / "agent_eval_summary.json").write_text(
        json.dumps({"numerical_faithfulness_pct": 100.0}), encoding="utf-8"
    )

    full_md = run_generate_report(
        results_dir=full_dir,
        output_path=tmp_path / "full_report.md",
        update_readme=True,
        readme_path=readme_file,
    ).read_text(encoding="utf-8")
    assert "PASS (<= 0.25 mL)" in full_md
    assert "FAIL (> 0.25 mL)" in full_md
    assert README_START_MARKER in readme_file.read_text(encoding="utf-8")


def test_ac09_malformed_artifacts_raise_benchmark_artifact_error(tmp_path: Path) -> None:
    # Missing files
    with pytest.raises(BenchmarkArtifactError):
        load_model_rows(tmp_path / "missing.csv")
    with pytest.raises(BenchmarkArtifactError):
        load_model_summary(tmp_path / "missing.json")
    with pytest.raises(BenchmarkArtifactError):
        load_hardware_reports([tmp_path / "missing_hw.json"])
    with pytest.raises(BenchmarkArtifactError):
        load_agent_summary(tmp_path / "missing_agent.json")

    # 0-byte CSV and header-only CSV
    zero_csv = tmp_path / "zero.csv"
    zero_csv.write_text("", encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        load_model_rows(zero_csv)

    hdr_csv = tmp_path / "hdr.csv"
    hdr_csv.write_text(",".join(MODEL_CSV_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        load_model_rows(hdr_csv)

    # Schema-invalid CSV row (wt_dice > 1.0, NaN, missing column)
    bad_csv = tmp_path / "bad_row.csv"
    row_dict = _make_model_row().model_dump(mode="json")
    row_dict["wt_dice"] = 1.5
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(row_dict)
    with pytest.raises(BenchmarkArtifactError):
        load_model_rows(bad_csv)

    nan_csv = tmp_path / "nan_row.csv"
    row_dict["wt_dice"] = "nan"
    with nan_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(row_dict)
    with pytest.raises(BenchmarkArtifactError):
        load_model_rows(nan_csv)

    # Invalid JSON & schema violations for summary, hardware, and agent JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        load_model_summary(bad_json)
    with pytest.raises(BenchmarkArtifactError):
        load_hardware_reports([bad_json])
    with pytest.raises(BenchmarkArtifactError):
        load_agent_summary(bad_json)

    wrong_schema_json = tmp_path / "wrong_schema.json"
    wrong_schema_json.write_text(json.dumps({"unexpected": 123}), encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        load_model_summary(wrong_schema_json)
    with pytest.raises(BenchmarkArtifactError):
        load_hardware_reports([wrong_schema_json])

    array_json = tmp_path / "array_agent.json"
    array_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(BenchmarkArtifactError):
        load_agent_summary(array_json)


def test_ac09_update_readme_markers_idempotency_and_corruption(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkArtifactError):
        update_readme_block(tmp_path / "missing_readme.md", "# Report\n")

    # 1. Append cleanly when README lacks trailing newline
    readme_no_nl = tmp_path / "README_no_nl.md"
    readme_no_nl.write_text("# Title\nIntro", encoding="utf-8")
    update_readme_block(readme_no_nl, "## Benchmarks\nTable")
    text1 = readme_no_nl.read_text(encoding="utf-8")
    assert text1.startswith("# Title\nIntro\n\n" + README_START_MARKER)
    assert text1.endswith(README_END_MARKER + "\n")

    # 2. Replace interior between markers while preserving prefix & suffix verbatim + idempotent
    readme_mid = tmp_path / "README_mid.md"
    readme_mid.write_text(
        f"# Header\n\nBefore section.\n\n{README_START_MARKER}\nOLD CONTENT\n{README_END_MARKER}\n\nAfter section.\n",
        encoding="utf-8",
    )
    update_readme_block(readme_mid, "NEW CONTENT")
    updated_once = readme_mid.read_text(encoding="utf-8")
    assert "Before section." in updated_once
    assert "After section." in updated_once
    assert "NEW CONTENT" in updated_once
    assert "OLD CONTENT" not in updated_once
    update_readme_block(readme_mid, "NEW CONTENT")
    assert readme_mid.read_text(encoding="utf-8") == updated_once

    # 3. Corrupted markers: start-only, end-only, reversed -> BenchmarkArtifactError & file untouched
    for name, body in (
        ("start_only.md", f"# Doc\n{README_START_MARKER}\nBody\n"),
        ("end_only.md", f"# Doc\nBody\n{README_END_MARKER}\n"),
        ("reversed.md", f"# Doc\n{README_END_MARKER}\nBody\n{README_START_MARKER}\n"),
    ):
        corrupt_readme = tmp_path / name
        corrupt_readme.write_text(body, encoding="utf-8")
        with pytest.raises(BenchmarkArtifactError):
            update_readme_block(corrupt_readme, "NEW CONTENT")
        assert corrupt_readme.read_text(encoding="utf-8") == body


def test_ac10_cli_entrypoints_happy_and_error_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Error exit codes (1)
    missing = str(tmp_path / "nope")
    assert bench_models.main(["--data-root", missing]) == 1
    assert bench_hardware.main(["--profile", "test", "--data-root", missing]) == 1
    assert generate_report.main(["--results-dir", missing]) == 1

    # Setup tiny synthetic dataset for happy-path CLI runs + targeted error runs
    data_root = tmp_path / "brats_cli"
    for i in range(6):
        _write_synthetic_case(data_root, f"BraTS-GLI-{i:05d}-100", include_seg=True)

    # Full mode without VLM flags -> exit 1
    assert (
        bench_hardware.main(
            ["--profile", "test", "--data-root", str(data_root), "--device", "cpu", "--mode", "full"]
        )
        == 1
    )

    def cli_stub_factory(backend: BackendName, device: str = "auto") -> BaseSegmenter:
        return _StubSegmenter(
            backend=backend,
            device_str="cpu",
            param_count_value=4_800_000,
            mask_fn=lambda cid, b, shape: SegmentationMasks(
                wt=np.zeros(shape, dtype=bool),
                tc=np.zeros(shape, dtype=bool),
                et=np.zeros(shape, dtype=bool),
            ),
            latency_fn=lambda *_: 0.25,
            call_log=[],
        )

    orig_run_model = bench_models.run_model_benchmark
    orig_run_hw = bench_hardware.run_hardware_benchmark
    monkeypatch.setattr(
        bench_models,
        "run_model_benchmark",
        lambda *a, **kw: orig_run_model(*a, segmenter_factory=cli_stub_factory, **kw),
    )
    monkeypatch.setattr(
        bench_hardware,
        "run_hardware_benchmark",
        lambda *a, **kw: orig_run_hw(*a, segmenter_factory=cli_stub_factory, **kw),
    )

    results_dir = tmp_path / "results"
    csv_path = results_dir / "model_comparison.csv"
    sum_path = results_dir / "model_comparison_summary.json"
    hw_path = results_dir / "hardware_cli.json"

    # Happy path exit code 0 for bench_models.main
    rc_models = bench_models.main(
        [
            "--data-root",
            str(data_root),
            "--backends",
            "custom_unet",
            "--device",
            "cpu",
            "--limit",
            "1",
            "--top-k-failures",
            "0",
            "--output-csv",
            str(csv_path),
            "--summary-json",
            str(sum_path),
        ]
    )
    assert rc_models == 0 and csv_path.is_file() and sum_path.is_file()

    # Corrupted CSV + --resume -> exit 1
    bad_csv = tmp_path / "bad_resume.csv"
    bad_csv.write_text(",".join(MODEL_CSV_COLUMNS) + "\n" + "bad," * (len(MODEL_CSV_COLUMNS) - 1) + "bad\n", encoding="utf-8")
    assert (
        bench_models.main(
            [
                "--data-root",
                str(data_root),
                "--backends",
                "custom_unet",
                "--device",
                "cpu",
                "--resume",
                "--output-csv",
                str(bad_csv),
                "--summary-json",
                str(tmp_path / "bad_sum.json"),
            ]
        )
        == 1
    )

    # Happy path exit code 0 for bench_hardware.main
    rc_hw = bench_hardware.main(
        [
            "--profile",
            "cli_cpu",
            "--data-root",
            str(data_root),
            "--backend",
            "monai_segresnet",
            "--device",
            "cpu",
            "--mode",
            "seg-only",
            "--subset-size",
            "1",
            "--warmup",
            "0",
            "--output-json",
            str(hw_path),
        ]
    )
    assert rc_hw == 0 and hw_path.is_file()

    # Happy path exit code 0 for generate_report.main (including --update-readme)
    readme_cli = tmp_path / "README_cli.md"
    readme_cli.write_text("# CLI Project\n", encoding="utf-8")
    report_out = results_dir / "benchmark_report.md"
    rc_report = generate_report.main(
        [
            "--results-dir",
            str(results_dir),
            "--output",
            str(report_out),
            "--update-readme",
            "--readme-path",
            str(readme_cli),
        ]
    )
    assert rc_report == 0 and report_out.is_file()
    assert README_START_MARKER in readme_cli.read_text(encoding="utf-8")

    # generate_report.main error paths -> exit 1 (corrupt README markers & invalid parity tolerance)
    bad_readme = tmp_path / "README_bad.md"
    bad_readme.write_text(f"# Bad\n{README_START_MARKER}\n", encoding="utf-8")
    assert (
        generate_report.main(
            [
                "--results-dir",
                str(results_dir),
                "--output",
                str(tmp_path / "out_err.md"),
                "--update-readme",
                "--readme-path",
                str(bad_readme),
            ]
        )
        == 1
    )

    parity_dir = tmp_path / "parity_cli_results"
    parity_dir.mkdir()
    rep_mps = _make_hardware_report(
        "m4", "mps", "monai_segresnet",
        {"C1": {"WT": 10.0, "TC": 5.0, "ET": 2.0, "ED": 5.0}}, {"C1": 5},
    )
    rep_cuda = _make_hardware_report(
        "rtx", "cuda", "monai_segresnet",
        {"C1": {"WT": 10.0, "TC": 5.0, "ET": 2.0, "ED": 5.0}}, {"C1": 5},
    )
    (parity_dir / "hardware_m4.json").write_text(rep_mps.model_dump_json(), encoding="utf-8")
    (parity_dir / "hardware_rtx.json").write_text(rep_cuda.model_dump_json(), encoding="utf-8")
    assert (
        generate_report.main(
            [
                "--results-dir",
                str(parity_dir),
                "--output",
                str(tmp_path / "parity_err.md"),
                "--parity-tolerance-ml",
                "0",
            ]
        )
        == 1
    )


@pytest.mark.integration
def test_integration_real_brats_smoke(tmp_path: Path) -> None:
    data_root = Path("data/training_data1_v2")
    ckpt = Path("src/model/brats_unet_mps.pth")
    if not data_root.is_dir() or not ckpt.is_file():
        pytest.skip("Real BraTS dataset or Phase 1 checkpoint not present locally.")

    rows, summary = run_model_benchmark(
        data_root=data_root,
        backends=("custom_unet",),
        device="auto",
        limit=1,
        output_csv=tmp_path / "model_comparison.csv",
        summary_json=tmp_path / "summary.json",
        failure_dir=tmp_path / "failures",
        top_k_failures=0,
    )
    assert len(rows) == 1
    assert summary.num_cases == 1

    hw_report = run_hardware_benchmark(
        profile_name="smoke",
        data_root=data_root,
        backend="custom_unet",
        device="auto",
        mode="seg-only",
        subset_size=1,
        warmup_cases=0,
        output_json=tmp_path / "hardware_smoke.json",
    )
    assert hw_report.subset_size == 1
