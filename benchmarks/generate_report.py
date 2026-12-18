"""Aggregates Layer 2 CSV/JSON benchmark artifacts into standalone Markdown (optional README sync)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from benchmarks.bench_hardware import (
    HardwareBenchmarkReport,
    ParityDiffSummary,
    compute_mps_cuda_parity,
)
from benchmarks.bench_models import (
    BackendSummary,
    FailureCaseRecord,
    ModelBenchmarkSummary,
    ModelCaseMetric,
    build_backend_summaries,
    select_top_failure_cases,
)
from benchmarks.split_utils import BenchmarkArtifactError, BenchmarkError, MetricStats

DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_REPORT_PATH = Path("results/benchmark_report.md")
DEFAULT_README_PATH = Path("README.md")
README_START_MARKER = "<!-- BENCHMARK_REPORT_START -->"
README_END_MARKER = "<!-- BENCHMARK_REPORT_END -->"


def load_model_rows(csv_path: Path) -> list[ModelCaseMetric]:
    """Load and validate Benchmark A per-case CSV rows."""
    path = Path(csv_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise BenchmarkArtifactError(f"Model comparison CSV is missing or empty: {path}")

    rows: list[ModelCaseMetric] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, raw_row in enumerate(reader, start=1):
                try:
                    rows.append(ModelCaseMetric.model_validate(raw_row))
                except ValidationError as exc:
                    raise BenchmarkArtifactError(
                        f"Invalid row {idx} in {path}: {exc}"
                    ) from exc
    except OSError as exc:
        raise BenchmarkArtifactError(f"Failed to read {path}: {exc}") from exc

    if not rows:
        raise BenchmarkArtifactError(f"Model comparison CSV contains zero data rows: {path}")
    return rows


def load_model_summary(summary_path: Path) -> ModelBenchmarkSummary:
    """Load and validate Benchmark A JSON summary."""
    path = Path(summary_path)
    if not path.is_file():
        raise BenchmarkArtifactError(f"Model benchmark summary JSON not found: {path}")
    try:
        return ModelBenchmarkSummary.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise BenchmarkArtifactError(f"Invalid model benchmark summary at {path}: {exc}") from exc


def load_hardware_reports(paths: Sequence[Path]) -> list[HardwareBenchmarkReport]:
    """Load and validate one or more Benchmark B hardware JSON reports."""
    reports: list[HardwareBenchmarkReport] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise BenchmarkArtifactError(f"Hardware benchmark report not found: {path}")
        try:
            reports.append(
                HardwareBenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))
            )
        except (OSError, ValidationError, ValueError) as exc:
            raise BenchmarkArtifactError(
                f"Invalid hardware benchmark report at {path}: {exc}"
            ) from exc
    return reports


def load_agent_summary(path: Path) -> dict[str, Any]:
    """Load optional Layer 3 agent evaluation summary JSON."""
    file_path = Path(path)
    if not file_path.is_file():
        raise BenchmarkArtifactError(f"Agent evaluation summary JSON not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkArtifactError(
            f"Invalid JSON in agent evaluation summary {file_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise BenchmarkArtifactError(
            f"Expected JSON object in agent evaluation summary {file_path}, got {type(data).__name__}."
        )
    return data


def _fmt_mean_std_med(stats: MetricStats, decimals: int = 3) -> str:
    return f"{stats.mean:.{decimals}f} ± {stats.std:.{decimals}f} ({stats.median:.{decimals}f})"


def _fmt_mean_std(stats: MetricStats, decimals: int = 2) -> str:
    return f"{stats.mean:.{decimals}f} ± {stats.std:.{decimals}f}"


def _render_model_comparison_section(
    backends: Sequence[BackendSummary],
) -> list[str]:
    lines = [
        "## Benchmark A: 3D Segmentation Model Comparison",
        "",
        "| Backend | Device | Cases | Params (M) | WT Dice (Mean ± Std / Med) | TC Dice (Mean ± Std / Med) | ET Dice (Mean ± Std / Med) | WT Abs Err (mL) | ET Abs Err (mL) | Latency (s/vol) | Peak Mem (GB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in backends:
        lines.append(
            f"| `{item.backend}` | `{item.device}` | {item.num_cases} | {item.params_millions:.2f} | "
            f"{_fmt_mean_std_med(item.wt_dice, 3)} | {_fmt_mean_std_med(item.tc_dice, 3)} | "
            f"{_fmt_mean_std_med(item.et_dice, 3)} | {_fmt_mean_std(item.abs_err_wt_ml, 2)} | "
            f"{_fmt_mean_std(item.abs_err_et_ml, 2)} | {_fmt_mean_std(item.inference_time_sec, 2)} | "
            f"{_fmt_mean_std(item.peak_memory_gb, 2)} |"
        )
    lines.append("")
    return lines


def _render_failure_cases_section(
    failure_records: Sequence[FailureCaseRecord],
) -> list[str]:
    lines = [
        "### Top Failure Cases (Largest Delta ET Dice: SegResNet - CustomUNet)",
        "",
        "| Rank | Case ID | CustomUNet ET Dice | SegResNet ET Dice | Delta ET Dice | Peak Slice | Overlay |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for rec in failure_records:
        overlay_cell = f"`{rec.overlay_path}`" if rec.overlay_path else "—"
        lines.append(
            f"| {rec.rank} | `{rec.case_id}` | {rec.unet_et_dice:.4f} | "
            f"{rec.segresnet_et_dice:.4f} | {rec.delta_et_dice:+.4f} | "
            f"{rec.peak_axial_slice} | {overlay_cell} |"
        )
    lines.append("")
    return lines


def _render_hardware_section(
    hardware_reports: Sequence[HardwareBenchmarkReport],
) -> list[str]:
    lines = [
        "## Benchmark B: Cross-Hardware Systems Profiling",
        "",
        "| Profile | Mode | Accelerator | Backend | Cases | Seg Latency (s) | Peak Mem (GB) | VLM Model | TTFT (ms) | Decode (tok/s) | End-to-End (s) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for rep in hardware_reports:
        vlm_model_cell = f"`{rep.vlm_model}`" if rep.vlm_model else "—"
        ttft_cell = (
            _fmt_mean_std(rep.aggregate_ttft_ms, 1) if rep.aggregate_ttft_ms is not None else "—"
        )
        tps_cell = (
            _fmt_mean_std(rep.aggregate_tokens_per_sec, 1)
            if rep.aggregate_tokens_per_sec is not None
            else "—"
        )
        lines.append(
            f"| `{rep.profile_name}` | `{rep.mode}` | `{rep.device}` | `{rep.backend}` | "
            f"{rep.subset_size} | {_fmt_mean_std(rep.aggregate_seg_latency_sec, 2)} | "
            f"{_fmt_mean_std(rep.aggregate_seg_peak_memory_gb, 2)} | {vlm_model_cell} | "
            f"{ttft_cell} | {tps_cell} | {_fmt_mean_std(rep.aggregate_end_to_end_sec, 2)} |"
        )
    lines.append("")
    return lines


def _collect_parity_summaries(
    hardware_reports: Sequence[HardwareBenchmarkReport],
    tolerance_ml: float,
) -> list[ParityDiffSummary]:
    parities: list[ParityDiffSummary] = []
    for idx_a in range(len(hardware_reports)):
        rep_a = hardware_reports[idx_a]
        dev_a = rep_a.device.split(":", 1)[0]
        for idx_b in range(idx_a + 1, len(hardware_reports)):
            rep_b = hardware_reports[idx_b]
            dev_b = rep_b.device.split(":", 1)[0]
            if rep_a.backend != rep_b.backend or dev_a == dev_b:
                continue
            parity = compute_mps_cuda_parity(rep_a, rep_b, tolerance_ml=tolerance_ml)
            if parity.compared_cases > 0:
                parities.append(parity)
    return parities


def _render_parity_section(parities: Sequence[ParityDiffSummary]) -> list[str]:
    lines = [
        "### Cross-Accelerator Numerical Parity",
        "",
        "| Profiles | Backend | Shared Cases | Max WT Diff (mL) | Max TC Diff (mL) | Max ET Diff (mL) | Max ED Diff (mL) | Peak Slice Match | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for p in parities:
        status = f"PASS (<= {p.tolerance_ml:.2f} mL)" if p.within_tolerance else f"FAIL (> {p.tolerance_ml:.2f} mL)"
        lines.append(
            f"| `{p.profile_a}` vs `{p.profile_b}` | `{p.backend}` | {p.compared_cases} | "
            f"{p.max_abs_volume_diff_ml['WT']:.4f} | {p.max_abs_volume_diff_ml['TC']:.4f} | "
            f"{p.max_abs_volume_diff_ml['ET']:.4f} | {p.max_abs_volume_diff_ml['ED']:.4f} | "
            f"{p.peak_slice_exact_match_rate * 100.0:.1f}% | {status} |"
        )
    lines.append("")
    return lines


def _render_agent_section(agent_summary: dict[str, Any]) -> list[str]:
    lines = [
        "## Layer 3: MedGemma 2 Agent Evaluation Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
    ]
    for key, val in agent_summary.items():
        if isinstance(val, float):
            val_str = f"{val:.4f}"
        elif isinstance(val, (dict, list)):
            val_str = f"`{json.dumps(val, sort_keys=True)}`"
        else:
            val_str = str(val)
        lines.append(f"| `{key}` | {val_str} |")
    lines.append("")
    return lines


def build_markdown_report(
    model_rows: Optional[list[ModelCaseMetric]] = None,
    model_summary: Optional[ModelBenchmarkSummary] = None,
    hardware_reports: Sequence[HardwareBenchmarkReport] = (),
    agent_summary: Optional[dict[str, Any]] = None,
    parity_tolerance_ml: float = 0.25,
) -> str:
    """Build a complete Markdown report from any non-empty subset of benchmark artifacts."""
    has_model = bool(model_summary is not None or model_rows)
    has_hw = len(hardware_reports) > 0
    has_agent = bool(agent_summary)

    if not (has_model or has_hw or has_agent):
        raise BenchmarkArtifactError(
            "No benchmark artifacts provided. Expected at least one of: "
            "model_comparison.csv, model_comparison_summary.json, hardware_*.json, "
            "or agent_eval_summary.json."
        )

    lines: list[str] = ["# Phase 2 Benchmark Report", ""]

    if has_model:
        backends: Sequence[BackendSummary]
        if model_summary is not None:
            backends = model_summary.backends
        else:
            assert model_rows is not None
            backends = build_backend_summaries(model_rows)
        lines.extend(_render_model_comparison_section(backends))

        failure_records: list[FailureCaseRecord] = []
        if model_summary is not None and model_summary.failure_cases:
            failure_records = list(model_summary.failure_cases)
        elif model_rows:
            slice_by_case = {r.case_id: r.peak_axial_slice for r in model_rows}
            for rank, (cid, unet_et, seg_et, delta_et) in enumerate(
                select_top_failure_cases(model_rows, top_k=5), start=1
            ):
                failure_records.append(
                    FailureCaseRecord(
                        rank=rank,
                        case_id=cid,
                        unet_et_dice=unet_et,
                        segresnet_et_dice=seg_et,
                        delta_et_dice=delta_et,
                        peak_axial_slice=slice_by_case.get(cid, 0),
                        overlay_path="",
                    )
                )
        if failure_records:
            lines.extend(_render_failure_cases_section(failure_records))

    if has_hw:
        lines.extend(_render_hardware_section(hardware_reports))
        parities = _collect_parity_summaries(hardware_reports, tolerance_ml=parity_tolerance_ml)
        if parities:
            lines.extend(_render_parity_section(parities))

    if has_agent and agent_summary is not None:
        lines.extend(_render_agent_section(agent_summary))

    return "\n".join(lines).rstrip() + "\n"


def update_readme_block(readme_path: Path, report_markdown: str) -> Path:
    """Safely inject or replace only the marker-fenced benchmark section in README.md."""
    path = Path(readme_path)
    if not path.is_file():
        raise BenchmarkArtifactError(f"README file not found for update: {path}")

    existing = path.read_text(encoding="utf-8")
    fenced = f"{README_START_MARKER}\n{report_markdown.strip()}\n{README_END_MARKER}"

    start_idx = existing.find(README_START_MARKER)
    end_idx = existing.find(README_END_MARKER)

    if (start_idx == -1) != (end_idx == -1):
        raise BenchmarkArtifactError(
            f"Malformed benchmark report markers in {path}: found only one of "
            f"{README_START_MARKER} / {README_END_MARKER}."
        )

    if start_idx != -1 and end_idx != -1:
        if end_idx < start_idx:
            raise BenchmarkArtifactError(
                f"Malformed benchmark report markers in {path}: end marker precedes start marker."
            )
        updated = (
            existing[:start_idx]
            + fenced
            + existing[end_idx + len(README_END_MARKER) :]
        )
    else:
        separator = "\n\n" if existing.endswith("\n") else "\n\n"
        updated = existing.rstrip("\n") + separator + fenced + "\n"

    path.write_text(updated, encoding="utf-8")
    return path


def generate_report(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_path: Path = DEFAULT_REPORT_PATH,
    update_readme: bool = False,
    readme_path: Path = DEFAULT_README_PATH,
    parity_tolerance_ml: float = 0.25,
) -> Path:
    """Discover artifacts under results_dir, write standalone Markdown, and optionally sync README."""
    res_dir = Path(results_dir)
    if not res_dir.exists() or not res_dir.is_dir():
        raise BenchmarkArtifactError(f"Results directory does not exist: {res_dir}")

    csv_path = res_dir / "model_comparison.csv"
    summary_path = res_dir / "model_comparison_summary.json"
    hw_paths = sorted(res_dir.glob("hardware_*.json"))
    agent_path = res_dir / "agent_eval_summary.json"

    model_rows = load_model_rows(csv_path) if csv_path.is_file() else None
    model_summary = load_model_summary(summary_path) if summary_path.is_file() else None
    hardware_reports = load_hardware_reports(hw_paths) if hw_paths else []
    agent_summary = load_agent_summary(agent_path) if agent_path.is_file() else None

    markdown = build_markdown_report(
        model_rows=model_rows,
        model_summary=model_summary,
        hardware_reports=hardware_reports,
        agent_summary=agent_summary,
        parity_tolerance_ml=parity_tolerance_ml,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    if update_readme:
        update_readme_block(readme_path=readme_path, report_markdown=markdown)

    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate Layer 2 CSV/JSON benchmark outputs into Markdown tables."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument("--parity-tolerance-ml", type=float, default=0.25)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        out_path = generate_report(
            results_dir=args.results_dir,
            output_path=args.output,
            update_readme=args.update_readme,
            readme_path=args.readme_path,
            parity_tolerance_ml=args.parity_tolerance_ml,
        )
    except (BenchmarkError, ValueError) as exc:
        print(f"Report generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Benchmark report written to {out_path}")
    if args.update_readme:
        print(f"README marker block updated in {args.readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
