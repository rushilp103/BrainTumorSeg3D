"""Benchmark A: 270-case Dice / volume-error / VRAM / latency comparison (U-Net vs SegResNet)."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.split_utils import (
    DEFAULT_DATA_ROOT,
    DEFAULT_HOLDOUT_SEED,
    DEFAULT_VAL_FRACTION,
    BenchmarkError,
    CaseRecord,
    GroundTruthNotFoundError,
    InsufficientCasesError,
    MetricStats,
    load_gt_region_masks,
    load_validation_split,
    summarize_metric,
)
from src.segmenters import (
    BackendName,
    BaseSegmenter,
    SegmentationBundle,
    SegmentationMasks,
    SegmenterError,
    get_segmenter,
)
from src.segmenters.quantify import (
    CONTOUR_COLORS,
    _normalize_slice_for_display,
    compute_region_dice,
    compute_volumes_ml,
    find_peak_axial_slice,
)

DEFAULT_BACKENDS: tuple[BackendName, BackendName] = ("custom_unet", "monai_segresnet")
DEFAULT_OUTPUT_CSV = Path("results/model_comparison.csv")
DEFAULT_SUMMARY_JSON = Path("results/model_comparison_summary.json")
DEFAULT_FAILURE_DIR = Path("results/failure_cases")


class ModelCaseMetric(BaseModel):
    """Per-case, per-backend Benchmark A evaluation record."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    backend: BackendName
    device: str
    params_millions: float = Field(ge=0.0, allow_inf_nan=False)
    wt_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    tc_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    et_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pred_wt_ml: float = Field(ge=0.0, allow_inf_nan=False)
    pred_tc_ml: float = Field(ge=0.0, allow_inf_nan=False)
    pred_et_ml: float = Field(ge=0.0, allow_inf_nan=False)
    pred_ed_ml: float = Field(ge=0.0, allow_inf_nan=False)
    gt_wt_ml: float = Field(ge=0.0, allow_inf_nan=False)
    gt_tc_ml: float = Field(ge=0.0, allow_inf_nan=False)
    gt_et_ml: float = Field(ge=0.0, allow_inf_nan=False)
    gt_ed_ml: float = Field(ge=0.0, allow_inf_nan=False)
    abs_err_wt_ml: float = Field(ge=0.0, allow_inf_nan=False)
    abs_err_tc_ml: float = Field(ge=0.0, allow_inf_nan=False)
    abs_err_et_ml: float = Field(ge=0.0, allow_inf_nan=False)
    abs_err_ed_ml: float = Field(ge=0.0, allow_inf_nan=False)
    inference_time_sec: float = Field(ge=0.0, allow_inf_nan=False)
    peak_memory_gb: float = Field(ge=0.0, allow_inf_nan=False)
    peak_axial_slice: int = Field(ge=0)


MODEL_CSV_COLUMNS: tuple[str, ...] = tuple(ModelCaseMetric.model_fields.keys())


class BackendSummary(BaseModel):
    """Aggregate Benchmark A statistics for a single segmentation backend."""

    model_config = ConfigDict(frozen=True)

    backend: BackendName
    device: str
    num_cases: int = Field(ge=1)
    params_millions: float = Field(ge=0.0, allow_inf_nan=False)
    wt_dice: MetricStats
    tc_dice: MetricStats
    et_dice: MetricStats
    abs_err_wt_ml: MetricStats
    abs_err_tc_ml: MetricStats
    abs_err_et_ml: MetricStats
    abs_err_ed_ml: MetricStats
    inference_time_sec: MetricStats
    peak_memory_gb: MetricStats


class FailureCaseRecord(BaseModel):
    """Top-K failure-mode record ranked by delta_et_dice = SegResNet - CustomUNet."""

    model_config = ConfigDict(frozen=True)

    rank: int = Field(ge=1)
    case_id: str
    unet_et_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    segresnet_et_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    delta_et_dice: float = Field(allow_inf_nan=False)
    peak_axial_slice: int = Field(ge=0)
    overlay_path: str


class ModelBenchmarkSummary(BaseModel):
    """Top-level JSON summary artifact produced by Benchmark A."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: str
    data_root: str
    seed: int
    val_fraction: float
    num_cases: int = Field(ge=1)
    backends: list[BackendSummary]
    failure_cases: list[FailureCaseRecord]


def _release_segmenter(segmenter: BaseSegmenter) -> None:
    """Release model weights and clear accelerator caches between backend runs."""
    device_type = segmenter._device.type if segmenter._device is not None else None
    segmenter._model = None
    segmenter._device = None
    gc.collect()
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def evaluate_case_against_gt(
    bundle: SegmentationBundle,
    seg_path: Path,
    params_millions: float,
) -> ModelCaseMetric:
    """Score a Layer 1 SegmentationBundle against its ground-truth seg.nii.gz mask."""
    gt_masks, gt_spacing = load_gt_region_masks(seg_path)
    gt_volumes = compute_volumes_ml(gt_masks.wt, gt_masks.tc, gt_masks.et, gt_spacing)
    pred_volumes = bundle.result.volumes_ml

    wt_dice = round(compute_region_dice(bundle.masks.wt, gt_masks.wt), 6)
    tc_dice = round(compute_region_dice(bundle.masks.tc, gt_masks.tc), 6)
    et_dice = round(compute_region_dice(bundle.masks.et, gt_masks.et), 6)

    return ModelCaseMetric(
        case_id=bundle.result.case_id,
        backend=bundle.result.backend,
        device=bundle.result.device,
        params_millions=round(float(params_millions), 4),
        wt_dice=wt_dice,
        tc_dice=tc_dice,
        et_dice=et_dice,
        pred_wt_ml=pred_volumes.WT,
        pred_tc_ml=pred_volumes.TC,
        pred_et_ml=pred_volumes.ET,
        pred_ed_ml=pred_volumes.ED,
        gt_wt_ml=gt_volumes.WT,
        gt_tc_ml=gt_volumes.TC,
        gt_et_ml=gt_volumes.ET,
        gt_ed_ml=gt_volumes.ED,
        abs_err_wt_ml=round(abs(pred_volumes.WT - gt_volumes.WT), 6),
        abs_err_tc_ml=round(abs(pred_volumes.TC - gt_volumes.TC), 6),
        abs_err_et_ml=round(abs(pred_volumes.ET - gt_volumes.ET), 6),
        abs_err_ed_ml=round(abs(pred_volumes.ED - gt_volumes.ED), 6),
        inference_time_sec=bundle.result.inference_time_sec,
        peak_memory_gb=bundle.result.peak_memory_gb,
        peak_axial_slice=bundle.result.peak_axial_slice,
    )


def select_top_failure_cases(
    rows: Sequence[ModelCaseMetric],
    top_k: int = 5,
) -> list[tuple[str, float, float, float]]:
    """Rank cases descending by delta_et_dice = monai_segresnet - custom_unet (tie-break: case_id)."""
    if top_k <= 0:
        return []

    by_case: dict[str, dict[str, float]] = {}
    for row in rows:
        by_case.setdefault(row.case_id, {})[row.backend] = row.et_dice

    deltas: list[tuple[str, float, float, float]] = []
    for case_id, scores in by_case.items():
        if "custom_unet" in scores and "monai_segresnet" in scores:
            unet_et = float(scores["custom_unet"])
            segresnet_et = float(scores["monai_segresnet"])
            delta_et = round(segresnet_et - unet_et, 6)
            deltas.append((case_id, unet_et, segresnet_et, delta_et))

    deltas.sort(key=lambda item: (-item[3], item[0]))
    return deltas[:top_k]


def _pick_comparison_slice(
    gt_masks: SegmentationMasks,
    unet_masks: SegmentationMasks,
    segresnet_masks: SegmentationMasks,
) -> int:
    if np.any(gt_masks.wt):
        return find_peak_axial_slice(gt_masks.wt)
    return find_peak_axial_slice(unet_masks.wt | segresnet_masks.wt)


def render_failure_comparison_overlay(
    case_dir: Path,
    seg_path: Path,
    unet_masks: SegmentationMasks,
    segresnet_masks: SegmentationMasks,
    case_id: str,
    unet_et_dice: float,
    segresnet_et_dice: float,
    output_path: Path,
) -> Path:
    """Render a headless 3-panel axial T1Gd comparison PNG (GT vs CustomUNet vs SegResNet)."""
    t1c_path = Path(case_dir) / f"{case_id}-t1c.nii.gz"
    t1c_vol = np.asarray(nib.load(str(t1c_path)).get_fdata(), dtype=np.float32)
    gt_masks, _ = load_gt_region_masks(seg_path)

    peak_slice = _pick_comparison_slice(gt_masks, unet_masks, segresnet_masks)
    t1c_2d = _normalize_slice_for_display(t1c_vol[:, :, peak_slice])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(15, 5), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    panels = [
        (axes[0], gt_masks, "Ground Truth (seg)"),
        (axes[1], unet_masks, f"CustomUNet3D (ET Dice={unet_et_dice:.3f})"),
        (axes[2], segresnet_masks, f"MONAISegResNet (ET Dice={segresnet_et_dice:.3f})"),
    ]
    contour_specs = (
        ("WT", "wt", 1.4),
        ("TC", "tc", 1.3),
        ("ET", "et", 1.2),
    )

    for ax, mask_bundle, title in panels:
        ax.imshow(t1c_2d, cmap="gray")
        for label_name, attr_name, lw in contour_specs:
            region_2d = np.asarray(getattr(mask_bundle, attr_name)[:, :, peak_slice], dtype=np.float32)
            if np.any(region_2d > 0.5) and np.any(region_2d < 0.5):
                ax.contour(
                    region_2d,
                    levels=[0.5],
                    colors=[CONTOUR_COLORS[label_name]],
                    linewidths=lw,
                )
        ax.set_title(title)
        ax.axis("off")

    legend_handles = [
        Line2D([0], [0], color=CONTOUR_COLORS["WT"], lw=2, label="WT (Whole Tumor)"),
        Line2D([0], [0], color=CONTOUR_COLORS["TC"], lw=2, label="TC (Tumor Core)"),
        Line2D([0], [0], color=CONTOUR_COLORS["ET"], lw=2, label="ET (Enhancing Tumor)"),
    ]
    delta_et = segresnet_et_dice - unet_et_dice
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        f"{case_id} — Failure Comparison (Delta ET Dice={delta_et:+.3f}, Axial Slice z={peak_slice})"
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def _load_existing_csv_rows(csv_path: Path) -> list[ModelCaseMetric]:
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return []
    deduped: dict[tuple[str, str], ModelCaseMetric] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            metric = ModelCaseMetric.model_validate(raw_row)
            deduped[(metric.case_id, metric.backend)] = metric
    return list(deduped.values())


def _append_csv_row(csv_path: Path, row: ModelCaseMetric) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MODEL_CSV_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(row.model_dump(mode="json"))
        handle.flush()


def _write_deduped_csv(csv_path: Path, rows: Sequence[ModelCaseMetric]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MODEL_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump(mode="json"))


def build_backend_summaries(
    rows: Sequence[ModelCaseMetric],
    backend_order: Optional[Sequence[BackendName]] = None,
) -> list[BackendSummary]:
    """Aggregate per-case Benchmark A rows into per-backend BackendSummary records."""
    grouped: dict[BackendName, list[ModelCaseMetric]] = {}
    for row in rows:
        grouped.setdefault(row.backend, []).append(row)

    ordered_backends: list[BackendName]
    if backend_order is not None:
        ordered_backends = [b for b in backend_order if b in grouped]
        for b in grouped:
            if b not in ordered_backends:
                ordered_backends.append(b)
    else:
        ordered_backends = list(grouped.keys())

    summaries: list[BackendSummary] = []
    for backend in ordered_backends:
        b_rows = grouped[backend]
        summaries.append(
            BackendSummary(
                backend=backend,
                device=b_rows[-1].device,
                num_cases=len(b_rows),
                params_millions=b_rows[-1].params_millions,
                wt_dice=summarize_metric([r.wt_dice for r in b_rows]),
                tc_dice=summarize_metric([r.tc_dice for r in b_rows]),
                et_dice=summarize_metric([r.et_dice for r in b_rows]),
                abs_err_wt_ml=summarize_metric([r.abs_err_wt_ml for r in b_rows]),
                abs_err_tc_ml=summarize_metric([r.abs_err_tc_ml for r in b_rows]),
                abs_err_et_ml=summarize_metric([r.abs_err_et_ml for r in b_rows]),
                abs_err_ed_ml=summarize_metric([r.abs_err_ed_ml for r in b_rows]),
                inference_time_sec=summarize_metric([r.inference_time_sec for r in b_rows]),
                peak_memory_gb=summarize_metric([r.peak_memory_gb for r in b_rows]),
            )
        )
    return summaries


def _export_failure_case_overlays(
    top_failures: Sequence[tuple[str, float, float, float]],
    case_by_id: dict[str, CaseRecord],
    device: str,
    failure_dir: Path,
    segmenter_factory: Callable[..., BaseSegmenter],
) -> list[FailureCaseRecord]:
    if not top_failures:
        return []

    target_cases = [case_by_id[case_id] for case_id, _, _, _ in top_failures if case_id in case_by_id]
    if not target_cases:
        return []

    unet_masks_by_id: dict[str, SegmentationMasks] = {}
    unet_seg = segmenter_factory("custom_unet", device=device)
    try:
        for case in target_cases:
            unet_masks_by_id[case.case_id] = unet_seg.predict_with_masks(case.case_dir).masks
    finally:
        _release_segmenter(unet_seg)

    records: list[FailureCaseRecord] = []
    segresnet_seg = segmenter_factory("monai_segresnet", device=device)
    try:
        for rank, (case_id, unet_et, segresnet_et, delta_et) in enumerate(top_failures, start=1):
            case = case_by_id.get(case_id)
            if case is None or case.seg_path is None:
                continue
            segresnet_masks = segresnet_seg.predict_with_masks(case.case_dir).masks
            gt_masks, _ = load_gt_region_masks(case.seg_path)
            peak_slice = _pick_comparison_slice(gt_masks, unet_masks_by_id[case_id], segresnet_masks)
            out_file = Path(failure_dir) / f"rank{rank}_{case_id}_deltaET_{delta_et:+.3f}.png"
            saved_path = render_failure_comparison_overlay(
                case_dir=case.case_dir,
                seg_path=case.seg_path,
                unet_masks=unet_masks_by_id[case_id],
                segresnet_masks=segresnet_masks,
                case_id=case_id,
                unet_et_dice=unet_et,
                segresnet_et_dice=segresnet_et,
                output_path=out_file,
            )
            records.append(
                FailureCaseRecord(
                    rank=rank,
                    case_id=case_id,
                    unet_et_dice=unet_et,
                    segresnet_et_dice=segresnet_et,
                    delta_et_dice=delta_et,
                    peak_axial_slice=peak_slice,
                    overlay_path=str(saved_path),
                )
            )
    finally:
        _release_segmenter(segresnet_seg)

    return records


def run_model_benchmark(
    data_root: Path = DEFAULT_DATA_ROOT,
    backends: Sequence[BackendName] = DEFAULT_BACKENDS,
    device: str = "auto",
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_HOLDOUT_SEED,
    limit: Optional[int] = None,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    failure_dir: Path = DEFAULT_FAILURE_DIR,
    top_k_failures: int = 5,
    resume: bool = False,
    segmenter_factory: Callable[..., BaseSegmenter] = get_segmenter,
) -> tuple[list[ModelCaseMetric], ModelBenchmarkSummary]:
    """Execute Benchmark A across the validation split with sequential backend loading."""
    if not backends:
        raise ValueError("At least one backend must be specified.")

    val_cases = load_validation_split(
        data_root=data_root,
        val_fraction=val_fraction,
        seed=seed,
        require_seg=True,
    )
    if limit is not None:
        if limit < 1:
            raise InsufficientCasesError(f"limit must be >= 1, got {limit}")
        val_cases = val_cases[:limit]

    if not val_cases:
        raise InsufficientCasesError("Validation split produced zero cases.")

    csv_path = Path(output_csv)
    summary_path = Path(summary_json)

    rows_by_key: dict[tuple[str, str], ModelCaseMetric] = {}
    if resume:
        existing_rows = _load_existing_csv_rows(csv_path)
        for row in existing_rows:
            rows_by_key[(row.case_id, row.backend)] = row
        # Rewrite cleanly if existing CSV had duplicates.
        if existing_rows:
            _write_deduped_csv(csv_path, list(rows_by_key.values()))
    else:
        if csv_path.exists():
            csv_path.unlink()

    target_case_ids = {case.case_id for case in val_cases}
    case_by_id = {case.case_id: case for case in val_cases}
    total_cases = len(val_cases)

    for backend in backends:
        pending_cases = [
            case for case in val_cases if (case.case_id, backend) not in rows_by_key
        ]
        if not pending_cases:
            print(f"[{backend}] All {total_cases} cases already present in {csv_path}; skipping.")
            continue

        segmenter = segmenter_factory(backend, device=device)
        try:
            params_millions = segmenter.parameter_count() / 1_000_000.0
            for idx, case in enumerate(pending_cases, start=1):
                if case.seg_path is None:
                    raise GroundTruthNotFoundError(f"Missing seg.nii.gz for {case.case_id}")
                bundle = segmenter.predict_with_masks(case.case_dir, save_overlay=False)
                metric = evaluate_case_against_gt(
                    bundle=bundle,
                    seg_path=case.seg_path,
                    params_millions=params_millions,
                )
                rows_by_key[(metric.case_id, metric.backend)] = metric
                _append_csv_row(csv_path, metric)
                print(
                    f"[{idx}/{len(pending_cases)}] {case.case_id} ({backend}) | "
                    f"WT={metric.wt_dice:.3f} TC={metric.tc_dice:.3f} ET={metric.et_dice:.3f} | "
                    f"{metric.inference_time_sec:.2f}s"
                )
        finally:
            _release_segmenter(segmenter)

    active_rows = [
        row
        for row in rows_by_key.values()
        if row.case_id in target_case_ids and row.backend in backends
    ]
    backend_summaries = build_backend_summaries(active_rows, backend_order=backends)

    top_failures = select_top_failure_cases(active_rows, top_k=top_k_failures)
    failure_records = _export_failure_case_overlays(
        top_failures=top_failures,
        case_by_id=case_by_id,
        device=device,
        failure_dir=Path(failure_dir),
        segmenter_factory=segmenter_factory,
    )

    summary = ModelBenchmarkSummary(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        data_root=str(data_root),
        seed=seed,
        val_fraction=val_fraction,
        num_cases=total_cases,
        backends=backend_summaries,
        failure_cases=failure_records,
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return active_rows, summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark A: 270-case 3D model comparison (CustomUNet3D vs MONAISegResNet)."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("custom_unet", "monai_segresnet"),
        default=list(DEFAULT_BACKENDS),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_HOLDOUT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--failure-dir", type=Path, default=DEFAULT_FAILURE_DIR)
    parser.add_argument("--top-k-failures", type=int, default=5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        _, summary = run_model_benchmark(
            data_root=args.data_root,
            backends=tuple(args.backends),
            device=args.device,
            val_fraction=args.val_fraction,
            seed=args.seed,
            limit=args.limit,
            output_csv=args.output_csv,
            summary_json=args.summary_json,
            failure_dir=args.failure_dir,
            top_k_failures=args.top_k_failures,
            resume=args.resume,
        )
    except (BenchmarkError, SegmenterError, ValueError) as exc:
        print(f"Benchmark A failed: {exc}", file=sys.stderr)
        return 1

    print("\nBenchmark A Summary:")
    for item in summary.backends:
        print(
            f"  {item.backend:16s} | n={item.num_cases:3d} | params={item.params_millions:.2f}M | "
            f"WT={item.wt_dice.mean:.4f} TC={item.tc_dice.mean:.4f} ET={item.et_dice.mean:.4f} | "
            f"lat={item.inference_time_sec.mean:.2f}s | mem={item.peak_memory_gb.mean:.2f}GB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
