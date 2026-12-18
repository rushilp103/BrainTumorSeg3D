"""Benchmark B: Dual-hardware profiler (M4 Pro vs RTX 5080 + pluggable OpenAI/llama.cpp VLM)."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import monai
import psutil
import torch
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.split_utils import (
    DEFAULT_DATA_ROOT,
    DEFAULT_HARDWARE_SUBSET_SIZE,
    DEFAULT_HOLDOUT_SEED,
    DEFAULT_VAL_FRACTION,
    BenchmarkError,
    MetricStats,
    VLMEndpointError,
    load_hardware_subset,
    summarize_metric,
)
from src.segmenters import (
    BackendName,
    BaseSegmenter,
    SegmentationResult,
    SegmenterError,
    get_segmenter,
    resolve_device,
)

HardwareMode = Literal["seg-only", "full"]
VOLUME_REGIONS: tuple[str, str, str, str] = ("WT", "TC", "ET", "ED")


class SystemProfile(BaseModel):
    """Host hardware and runtime software telemetry snapshot."""

    model_config = ConfigDict(frozen=True)

    profile_name: str
    hostname: str
    os_platform: str
    cpu_model: str
    total_ram_gb: float = Field(ge=0.0, allow_inf_nan=False)
    accelerator: str
    gpu_name: Optional[str] = None
    gpu_vram_total_gb: Optional[float] = None
    pytorch_version: str
    monai_version: str


class VLMRunMetric(BaseModel):
    """Streaming VLM latency and decode throughput metrics for one BraTS case."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    endpoint_url: str
    ttft_ms: float = Field(ge=0.0, allow_inf_nan=False)
    decode_tokens_per_sec: float = Field(ge=0.0, allow_inf_nan=False)
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: int = Field(ge=0)
    vlm_latency_sec: float = Field(ge=0.0, allow_inf_nan=False)
    response_preview: str


class HardwareCaseMetric(BaseModel):
    """Per-case hardware profiling metrics (3D segmentation + optional VLM stage)."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    backend: BackendName
    device: str
    seg_latency_sec: float = Field(ge=0.0, allow_inf_nan=False)
    seg_peak_memory_gb: float = Field(ge=0.0, allow_inf_nan=False)
    nvidia_smi_peak_gb: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    process_rss_gb: float = Field(ge=0.0, allow_inf_nan=False)
    volumes_ml: dict[str, float]
    enhancing_to_wt_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    peak_axial_slice: int = Field(ge=0)
    vlm: Optional[VLMRunMetric] = None
    end_to_end_sec: float = Field(ge=0.0, allow_inf_nan=False)


class ParityDiffSummary(BaseModel):
    """Cross-accelerator (e.g. MPS vs CUDA) numerical parity comparison summary."""

    model_config = ConfigDict(frozen=True)

    profile_a: str
    profile_b: str
    backend: BackendName
    compared_cases: int = Field(ge=0)
    max_abs_volume_diff_ml: dict[str, float]
    mean_abs_volume_diff_ml: dict[str, float]
    peak_slice_exact_match_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    tolerance_ml: float = Field(gt=0.0, allow_inf_nan=False)
    within_tolerance: bool


class HardwareBenchmarkReport(BaseModel):
    """Top-level JSON report produced by Benchmark B for one hardware profile."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: str
    mode: HardwareMode
    profile_name: str
    system: SystemProfile
    backend: BackendName
    device: str
    subset_size: int = Field(ge=1)
    seed: int
    warmup_cases: int = Field(ge=0)
    vlm_model: Optional[str] = None
    vlm_endpoint: Optional[str] = None
    aggregate_seg_latency_sec: MetricStats
    aggregate_seg_peak_memory_gb: MetricStats
    aggregate_end_to_end_sec: MetricStats
    aggregate_ttft_ms: Optional[MetricStats] = None
    aggregate_tokens_per_sec: Optional[MetricStats] = None
    cases: list[HardwareCaseMetric]


def _detect_cpu_model() -> str:
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            brand = proc.stdout.strip()
            if proc.returncode == 0 and brand:
                return brand
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def query_nvidia_smi_memory_gb() -> Optional[float]:
    """Query current GPU memory used via nvidia-smi (GiB); returns None when unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0:
        return None

    readings_mib: list[float] = []
    for line in proc.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            readings_mib.append(float(text))
        except ValueError:
            continue

    if not readings_mib:
        return None
    return round(max(readings_mib) / 1024.0, 4)


def collect_system_profile(profile_name: str, device: str) -> SystemProfile:
    """Collect host CPU, RAM, accelerator, and PyTorch/MONAI version metadata."""
    resolved = resolve_device(device)
    cpu_model = _detect_cpu_model()
    total_ram_gb = round(psutil.virtual_memory().total / float(1024**3), 2)

    gpu_name: Optional[str] = None
    gpu_vram_total_gb: Optional[float] = None
    if resolved.type == "cuda":
        gpu_name = torch.cuda.get_device_name(resolved)
        props = torch.cuda.get_device_properties(resolved)
        gpu_vram_total_gb = round(props.total_memory / float(1024**3), 2)
    elif resolved.type == "mps":
        gpu_name = f"{cpu_model} (Apple Silicon Unified GPU)"
        gpu_vram_total_gb = total_ram_gb

    return SystemProfile(
        profile_name=profile_name,
        hostname=socket.gethostname(),
        os_platform=platform.platform(),
        cpu_model=cpu_model,
        total_ram_gb=total_ram_gb,
        accelerator=str(resolved),
        gpu_name=gpu_name,
        gpu_vram_total_gb=gpu_vram_total_gb,
        pytorch_version=str(torch.__version__),
        monai_version=str(monai.__version__),
    )


def _normalize_chat_completions_url(endpoint_url: str) -> str:
    cleaned = endpoint_url.strip().rstrip("/")
    if not cleaned:
        raise VLMEndpointError("vlm_endpoint must be a non-empty URL.")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def probe_openai_vlm_stream(
    endpoint_url: str,
    model: str,
    seg_result: SegmentationResult,
    timeout_sec: float = 120.0,
    api_key: Optional[str] = None,
    max_tokens: int = 256,
) -> VLMRunMetric:
    """Stream /chat/completions from an OpenAI-compatible (llama.cpp) server and measure TTFT & tok/s."""
    if not model or not model.strip():
        raise VLMEndpointError("vlm_model must be a non-empty model identifier.")

    target_url = _normalize_chat_completions_url(endpoint_url)
    payload = {
        "model": model.strip(),
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a biomedical MRI research assistant (for research use only, "
                    "not for clinical diagnosis). Summarize the provided 3D BraTS volumetric "
                    "JSON payload concisely using exact figures."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Summarize the quantitative 3D segmentation metrics for case "
                    f"{seg_result.case_id}:\n{seg_result.model_dump_json()}"
                ),
            },
        ],
    }

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    chunks: list[str] = []
    streamed_token_chunks = 0
    prompt_tokens: Optional[int] = None
    completion_tokens_reported: Optional[int] = None
    saw_valid_sse_event = False

    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            status_code = getattr(response, "status", 200)
            if not (200 <= int(status_code) < 300):
                raise VLMEndpointError(
                    f"VLM endpoint {target_url} returned non-2xx HTTP status {status_code}."
                )

            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    saw_valid_sse_event = True
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    raise VLMEndpointError(
                        f"Malformed SSE JSON chunk from {target_url}: {data_str[:120]!r}"
                    ) from exc

                if not isinstance(event, dict):
                    raise VLMEndpointError(
                        f"Expected JSON object in SSE chunk from {target_url}, got {type(event).__name__}."
                    )

                saw_valid_sse_event = True

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens_reported = int(usage["completion_tokens"])

                timings = event.get("timings")
                if isinstance(timings, dict):
                    if prompt_tokens is None and isinstance(timings.get("prompt_n"), int):
                        prompt_tokens = int(timings["prompt_n"])
                    if completion_tokens_reported is None and isinstance(timings.get("predicted_n"), int):
                        completion_tokens_reported = int(timings["predicted_n"])

                choices = event.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    if isinstance(delta, dict):
                        text_piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if isinstance(text_piece, str) and text_piece:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            chunks.append(text_piece)
                            streamed_token_chunks += 1
    except VLMEndpointError:
        raise
    except urllib.error.HTTPError as exc:
        raise VLMEndpointError(
            f"VLM endpoint {target_url} failed with HTTP {exc.code}: {exc.reason}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise VLMEndpointError(f"Unable to reach VLM endpoint {target_url}: {exc}") from exc

    t_end = time.perf_counter()
    if not saw_valid_sse_event:
        raise VLMEndpointError(
            f"VLM endpoint {target_url} returned no valid SSE 'data:' events."
        )

    completion_tokens = (
        completion_tokens_reported
        if completion_tokens_reported is not None
        else streamed_token_chunks
    )
    if completion_tokens <= 0 and not chunks:
        raise VLMEndpointError(
            f"VLM endpoint {target_url} completed without emitting any completion tokens."
        )

    vlm_latency_sec = max(0.0, t_end - t_start)
    ttft_sec = (t_first_token - t_start) if t_first_token is not None else vlm_latency_sec
    decode_sec = max(1e-6, t_end - t_first_token) if t_first_token is not None else max(1e-6, vlm_latency_sec)
    decode_tps = float(completion_tokens) / decode_sec

    full_text = "".join(chunks).strip()
    return VLMRunMetric(
        model_name=model.strip(),
        endpoint_url=target_url,
        ttft_ms=round(max(0.0, ttft_sec * 1000.0), 3),
        decode_tokens_per_sec=round(max(0.0, decode_tps), 3),
        prompt_tokens=prompt_tokens,
        completion_tokens=int(completion_tokens),
        vlm_latency_sec=round(vlm_latency_sec, 4),
        response_preview=full_text[:240],
    )


def compute_mps_cuda_parity(
    report_a: HardwareBenchmarkReport,
    report_b: HardwareBenchmarkReport,
    tolerance_ml: float = 0.25,
) -> ParityDiffSummary:
    """Compare per-case physical volumes (mL) and peak slices across two hardware reports."""
    if tolerance_ml <= 0.0:
        raise ValueError(f"tolerance_ml must be > 0, got {tolerance_ml}")
    if report_a.backend != report_b.backend:
        raise ValueError(
            f"Cannot compare parity across different backends: "
            f"'{report_a.backend}' vs '{report_b.backend}'."
        )

    cases_a = {c.case_id: c for c in report_a.cases}
    cases_b = {c.case_id: c for c in report_b.cases}
    shared_ids = sorted(set(cases_a).intersection(cases_b))

    if not shared_ids:
        zeros = {region: 0.0 for region in VOLUME_REGIONS}
        return ParityDiffSummary(
            profile_a=report_a.profile_name,
            profile_b=report_b.profile_name,
            backend=report_a.backend,
            compared_cases=0,
            max_abs_volume_diff_ml=zeros,
            mean_abs_volume_diff_ml=zeros,
            peak_slice_exact_match_rate=0.0,
            tolerance_ml=tolerance_ml,
            within_tolerance=False,
        )

    diffs_by_region: dict[str, list[float]] = {region: [] for region in VOLUME_REGIONS}
    exact_slice_matches = 0

    for case_id in shared_ids:
        ca = cases_a[case_id]
        cb = cases_b[case_id]
        if ca.peak_axial_slice == cb.peak_axial_slice:
            exact_slice_matches += 1
        for region in VOLUME_REGIONS:
            val_a = float(ca.volumes_ml.get(region, 0.0))
            val_b = float(cb.volumes_ml.get(region, 0.0))
            diffs_by_region[region].append(abs(val_a - val_b))

    max_diffs = {
        region: round(max(vals), 6) for region, vals in diffs_by_region.items()
    }
    mean_diffs = {
        region: round(sum(vals) / len(vals), 6) for region, vals in diffs_by_region.items()
    }
    match_rate = round(exact_slice_matches / len(shared_ids), 4)
    within_tol = all(diff <= tolerance_ml for diff in max_diffs.values())

    return ParityDiffSummary(
        profile_a=report_a.profile_name,
        profile_b=report_b.profile_name,
        backend=report_a.backend,
        compared_cases=len(shared_ids),
        max_abs_volume_diff_ml=max_diffs,
        mean_abs_volume_diff_ml=mean_diffs,
        peak_slice_exact_match_rate=match_rate,
        tolerance_ml=tolerance_ml,
        within_tolerance=within_tol,
    )


def _release_segmenter(segmenter: BaseSegmenter) -> None:
    device_type = segmenter._device.type if segmenter._device is not None else None
    segmenter._model = None
    segmenter._device = None
    gc.collect()
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def run_hardware_benchmark(
    profile_name: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    backend: BackendName = "monai_segresnet",
    device: str = "auto",
    mode: HardwareMode = "seg-only",
    subset_size: int = DEFAULT_HARDWARE_SUBSET_SIZE,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_HOLDOUT_SEED,
    warmup_cases: int = 1,
    output_json: Optional[Path] = None,
    vlm_endpoint: Optional[str] = None,
    vlm_model: Optional[str] = None,
    vlm_timeout_sec: float = 120.0,
    vlm_api_key: Optional[str] = None,
    vlm_max_tokens: int = 256,
    segmenter_factory: Callable[..., BaseSegmenter] = get_segmenter,
    vlm_runner: Optional[Callable[[SegmentationResult], VLMRunMetric]] = None,
) -> HardwareBenchmarkReport:
    """Profile Layer 1 3D segmentation (and optional OpenAI/llama.cpp VLM) on a deterministic subset."""
    if not profile_name or not profile_name.strip():
        raise ValueError("profile_name must be a non-empty string.")
    if mode not in ("seg-only", "full"):
        raise ValueError(f"Unsupported hardware benchmark mode '{mode}'. Expected 'seg-only' or 'full'.")
    if warmup_cases < 0:
        raise ValueError(f"warmup_cases must be >= 0, got {warmup_cases}")

    active_vlm_runner: Optional[Callable[[SegmentationResult], VLMRunMetric]] = None
    normalized_endpoint: Optional[str] = None
    if mode == "full":
        if vlm_runner is not None:
            active_vlm_runner = vlm_runner
            normalized_endpoint = vlm_endpoint
        else:
            if not vlm_endpoint or not vlm_model:
                raise VLMEndpointError(
                    "mode='full' requires both --vlm-endpoint and --vlm-model "
                    "(or an injected vlm_runner)."
                )
            normalized_endpoint = _normalize_chat_completions_url(vlm_endpoint)

            def _default_vlm_runner(seg_res: SegmentationResult) -> VLMRunMetric:
                return probe_openai_vlm_stream(
                    endpoint_url=vlm_endpoint,
                    model=vlm_model,
                    seg_result=seg_res,
                    timeout_sec=vlm_timeout_sec,
                    api_key=vlm_api_key,
                    max_tokens=vlm_max_tokens,
                )

            active_vlm_runner = _default_vlm_runner

    cases = load_hardware_subset(
        data_root=data_root,
        subset_size=subset_size,
        val_fraction=val_fraction,
        seed=seed,
        require_seg=False,
    )
    system_profile = collect_system_profile(profile_name=profile_name.strip(), device=device)
    resolved_device = resolve_device(device)

    segmenter = segmenter_factory(backend, device=device)
    case_metrics: list[HardwareCaseMetric] = []
    try:
        for warmup_idx in range(warmup_cases):
            warmup_case = cases[warmup_idx % len(cases)]
            warmup_seg = segmenter.predict(warmup_case.case_dir, save_overlay=False)
            if active_vlm_runner is not None:
                _ = active_vlm_runner(warmup_seg)
            print(f"[warmup {warmup_idx + 1}/{warmup_cases}] {warmup_case.case_id} ({backend}) discarded")

        for idx, case in enumerate(cases, start=1):
            seg_result = segmenter.predict(case.case_dir, save_overlay=False)
            rss_gb = round(psutil.Process().memory_info().rss / float(1024**3), 4)
            nvidia_gb = query_nvidia_smi_memory_gb() if resolved_device.type == "cuda" else None

            vlm_metric: Optional[VLMRunMetric] = None
            if active_vlm_runner is not None:
                vlm_metric = active_vlm_runner(seg_result)

            end_to_end = round(
                seg_result.inference_time_sec + (vlm_metric.vlm_latency_sec if vlm_metric else 0.0),
                4,
            )
            record = HardwareCaseMetric(
                case_id=seg_result.case_id,
                backend=seg_result.backend,
                device=seg_result.device,
                seg_latency_sec=seg_result.inference_time_sec,
                seg_peak_memory_gb=seg_result.peak_memory_gb,
                nvidia_smi_peak_gb=nvidia_gb,
                process_rss_gb=rss_gb,
                volumes_ml=seg_result.volumes_ml.model_dump(mode="json"),
                enhancing_to_wt_ratio=seg_result.enhancing_to_wt_ratio,
                peak_axial_slice=seg_result.peak_axial_slice,
                vlm=vlm_metric,
                end_to_end_sec=end_to_end,
            )
            case_metrics.append(record)
            vlm_suffix = (
                f" | TTFT={vlm_metric.ttft_ms:.1f}ms tok/s={vlm_metric.decode_tokens_per_sec:.1f}"
                if vlm_metric is not None
                else ""
            )
            print(
                f"[{idx}/{len(cases)}] {case.case_id} ({profile_name}/{backend}) | "
                f"seg={record.seg_latency_sec:.2f}s mem={record.seg_peak_memory_gb:.2f}GB"
                f"{vlm_suffix} | e2e={record.end_to_end_sec:.2f}s"
            )
    finally:
        _release_segmenter(segmenter)

    vlm_ttfts = [m.vlm.ttft_ms for m in case_metrics if m.vlm is not None]
    vlm_tps = [m.vlm.decode_tokens_per_sec for m in case_metrics if m.vlm is not None]

    report = HardwareBenchmarkReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        profile_name=profile_name.strip(),
        system=system_profile,
        backend=backend,
        device=str(resolved_device),
        subset_size=len(case_metrics),
        seed=seed,
        warmup_cases=warmup_cases,
        vlm_model=vlm_model or (case_metrics[0].vlm.model_name if case_metrics[0].vlm else None),
        vlm_endpoint=normalized_endpoint or (
            case_metrics[0].vlm.endpoint_url if case_metrics[0].vlm else None
        ),
        aggregate_seg_latency_sec=summarize_metric([m.seg_latency_sec for m in case_metrics]),
        aggregate_seg_peak_memory_gb=summarize_metric([m.seg_peak_memory_gb for m in case_metrics]),
        aggregate_end_to_end_sec=summarize_metric([m.end_to_end_sec for m in case_metrics]),
        aggregate_ttft_ms=summarize_metric(vlm_ttfts) if vlm_ttfts else None,
        aggregate_tokens_per_sec=summarize_metric(vlm_tps) if vlm_tps else None,
        cases=case_metrics,
    )

    out_path = (
        Path(output_json)
        if output_json is not None
        else Path("results") / f"hardware_{profile_name.strip()}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark B: Dual-hardware 3D segmenter (+ optional OpenAI/llama.cpp VLM) profiler."
    )
    parser.add_argument("--profile", required=True, type=str, help="Hardware profile label (e.g. m4_pro, rtx5080).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--backend",
        choices=("custom_unet", "monai_segresnet"),
        default="monai_segresnet",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mode", choices=("seg-only", "full"), default="seg-only")
    parser.add_argument("--subset-size", type=int, default=DEFAULT_HARDWARE_SUBSET_SIZE)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_HOLDOUT_SEED)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--vlm-endpoint", type=str, default=None)
    parser.add_argument("--vlm-model", type=str, default=None)
    parser.add_argument("--vlm-timeout-sec", type=float, default=120.0)
    parser.add_argument("--vlm-api-key", type=str, default=None)
    parser.add_argument("--vlm-max-tokens", type=int, default=256)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_hardware_benchmark(
            profile_name=args.profile,
            data_root=args.data_root,
            backend=args.backend,
            device=args.device,
            mode=args.mode,
            subset_size=args.subset_size,
            val_fraction=args.val_fraction,
            seed=args.seed,
            warmup_cases=args.warmup,
            output_json=args.output_json,
            vlm_endpoint=args.vlm_endpoint,
            vlm_model=args.vlm_model,
            vlm_timeout_sec=args.vlm_timeout_sec,
            vlm_api_key=args.vlm_api_key,
            vlm_max_tokens=args.vlm_max_tokens,
        )
    except (BenchmarkError, SegmenterError, ValueError) as exc:
        print(f"Benchmark B failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nBenchmark B Summary ({report.profile_name} | {report.mode} | n={report.subset_size}): "
        f"seg={report.aggregate_seg_latency_sec.mean:.2f}s "
        f"mem={report.aggregate_seg_peak_memory_gb.mean:.2f}GB "
        f"e2e={report.aggregate_end_to_end_sec.mean:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
