# Layer 2: Offline Model and Cross-Hardware Benchmarking Suite

## 1. Objective and Scope Boundaries

Build **Layer 2** of the Phase 2 High-ROI Hybrid Architecture from [`PHASE2_HYBRID_BLUEPRINT.md`](../../PHASE2_HYBRID_BLUEPRINT.md): a reproducible, typed offline benchmarking and reporting suite under `benchmarks/` that evaluates Layer 1's swappable 3D segmenters ([`src/segmenters/__init__.py`](../../src/segmenters/__init__.py)) on the exact Phase 1 holdout split, profiles dual-hardware latency/memory/VLM throughput, and aggregates artifacts into Markdown tables.

```mermaid
flowchart TD
    DataRoot["BraTS Dataset (data/training_data1_v2)"] --> SplitUtils["benchmarks/split_utils.py (seed=42 Holdout & 25-Case Subset)"]
    SplitUtils -->|"270 Val Cases"| BenchModels["benchmarks/bench_models.py (CustomUNet3D vs MONAISegResNet)"]
    SplitUtils -->|"25-Case Subset"| BenchHw["benchmarks/bench_hardware.py (seg-only or full mode)"]
    Layer1["Layer 1: src/segmenters (get_segmenter)"] --> BenchModels
    Layer1 --> BenchHw
    VlmServer["Local OpenAI/llama.cpp Server (Optional full mode)"] -.->|"SSE Stream: TTFT & tok/s"| BenchHw
    BenchModels --> ModelCsv["results/model_comparison.csv & Summary JSON"]
    BenchModels --> FailurePngs["results/failure_cases/*.png (Top-5 Delta ET Dice)"]
    BenchHw --> HwJson["results/hardware_profile.json (M4 Pro / RTX 5080)"]
    ModelCsv --> GenReport["benchmarks/generate_report.py"]
    HwJson --> GenReport
    GenReport --> ReportMd["results/benchmark_report.md (Optional --update-readme)"]
```

### In-Scope Deliverables
- Synthesize this architecture specification into [`docs/plans/layer2-offline-benchmarking-suite.md`](layer2-offline-benchmarking-suite.md) before writing Python code.
- Implement deterministic BraTS discovery, exact `seed=42` (`val_fraction=0.2`) holdout parity with [`src/data/dataset.py`](../../src/data/dataset.py), deterministic 25-case (configurable) hardware subset selection, and ground-truth `seg.nii.gz` region loading in [`benchmarks/split_utils.py`](../../benchmarks/split_utils.py).
- Implement Benchmark A (270-case model comparison) in [`benchmarks/bench_models.py`](../../benchmarks/bench_models.py): sequential `custom_unet` vs. `monai_segresnet` evaluation, per-case and aggregate (`mean`/`std`/`median`) `WT`/`TC`/`ET` Dice, ground-truth absolute volume error (mL), parameter count (M), latency, peak memory, `--resume` checkpointing, CSV + summary JSON export, and top-5 failure-case (`delta_et_dice = segresnet_et_dice - unet_et_dice`) headless 3-panel comparison PNGs under `results/failure_cases/`.
- Implement Benchmark B (dual-hardware systems profiler) in [`benchmarks/bench_hardware.py`](../../benchmarks/bench_hardware.py): `--mode seg-only` (immediate Layer 1 MPS/CUDA profiling with warmup exclusion, system hardware telemetry, optional `nvidia-smi` peak memory, and MPS-vs-CUDA numerical parity comparator) and `--mode full` (pluggable OpenAI-compatible `llama.cpp` SSE streaming probe measuring TTFT in ms, decode `tokens/sec`, and end-to-end turnaround, with an injectable runner hook for Layer 3).
- Implement report aggregation in [`benchmarks/generate_report.py`](../../benchmarks/generate_report.py): aggregates whichever benchmark CSV/JSON artifacts exist in `results/` into standalone [`results/benchmark_report.md`](../../results/benchmark_report.md) by default, with an opt-in `--update-readme` flag that safely replaces only marker-fenced blocks in [`README.md`](../../README.md).
- Add fast, 100% offline unit tests (plus an optional `@pytest.mark.integration` smoke test) in [`tests/test_benchmarks.py`](../../tests/test_benchmarks.py).

### Out-of-Scope Non-Goals
- Executing the full 270-case RTX 5080 run or live 25-case M4 Pro hardware benchmark during implementation (code + automated tests only; the user runs full benchmarks on each target rig).
- Implementing Layer 3 (`src/agent/client.py`, `tools.py`, `prompts.py`, `runner.py`, `verifier.py`) or modifying Layer 1 (`src/segmenters/`) or Phase 1 scripts (`src/model/`, `src/data/`, `src/training/`, `src/inference/`).
- Modifying [`README.md`](../../README.md) by default during report generation (only mutated when `--update-readme` is explicitly passed).
- Adding new third-party dependencies to [`requirements.txt`](../../requirements.txt) (the optional OpenAI/`llama.cpp` SSE streaming probe uses Python stdlib `urllib.request`/`http.client`).

---

## 2. Numbered Acceptance Criteria

- **`AC-01` (Exact Holdout Split Parity):** `benchmarks/split_utils.py::split_holdout_cases(..., val_fraction=0.2, seed=42)` returns the exact same ordered list of validation `case_id`s as [`src/data/dataset.py`](../../src/data/dataset.py)`::split_holdout_data_list` without mutating `sys.path` or requiring Phase 1 imports.
- **`AC-02` (Deterministic Hardware Subset):** `load_hardware_subset(..., subset_size=25, val_fraction=0.2, seed=42)` returns a deterministic, repeatable prefix of the validation holdout split; requesting `subset_size < 1` or `subset_size > len(val_cases)` raises `InsufficientCasesError`.
- **`AC-03` (Benchmark A Metrics & Schema):** `benchmarks/bench_models.py` evaluates each selected backend via `get_segmenter(backend, device)` sequentially, computes `WT`/`TC`/`ET` 3D Dice via [`src/segmenters/quantify.py`](../../src/segmenters/quantify.py)`::compute_region_dice`, computes ground-truth volumes and absolute volume errors (`|pred_ml - gt_ml|`) for `WT`/`TC`/`ET`/`ED`, records `params_millions`, `inference_time_sec`, and `peak_memory_gb`, and writes validated CSV rows plus `ModelBenchmarkSummary` JSON with `mean`/`std`/`median` stats and no NaN/Inf values.
- **`AC-04` (Resumable Benchmark A Execution):** Re-running `bench_models.py --resume` against an existing partial CSV skips already-recorded `(case_id, backend)` pairs, appends only missing rows, avoids duplicate entries, and computes final summary statistics over the complete deduplicated dataset.
- **`AC-05` (Top-K Failure-Mode Extraction & Headless Overlays):** Given cases evaluated on both `custom_unet` and `monai_segresnet`, `select_top_failure_cases(..., top_k=5)` ranks cases descending by `delta_et_dice = segresnet_et_dice - unet_et_dice` (tie-broken by `case_id` ascending) and `render_failure_comparison_overlay` saves non-empty headless PNG files (3-panel axial `t1c`: Ground Truth, CustomUNet3D, MONAISegResNet with `WT`/`TC`/`ET` contours) under `results/failure_cases/`.
- **`AC-06` (Benchmark B `seg-only` Profiling & Warmup Exclusion):** `benchmarks/bench_hardware.py --mode seg-only` runs `warmup_cases` (default 1) excluded from recorded metrics, captures `SystemProfile` (OS, CPU, RAM, accelerator, GPU/VRAM, PyTorch/MONAI versions), records per-case `seg_latency_sec`, `seg_peak_memory_gb`, `process_rss_gb`, optional `nvidia_smi_peak_gb` (`None` on macOS/CPU), and physical `volumes_ml`, and outputs a Pydantic-validated `HardwareBenchmarkReport` JSON.
- **`AC-07` (Benchmark B `full` Mode OpenAI/`llama.cpp` VLM Probe):** `benchmarks/bench_hardware.py --mode full --vlm-endpoint URL --vlm-model MODEL` streams `/chat/completions` (`temperature=0.0`, `stream=True`), measures accurate `ttft_ms` (>= 0.0), `decode_tokens_per_sec` (>= 0.0), `vlm_latency_sec`, and `end_to_end_sec = seg_latency_sec + vlm_latency_sec`, and raises `VLMEndpointError` on unreachable endpoints, non-2xx responses, or missing `--vlm-endpoint`/`--vlm-model` flags.
- **`AC-08` (MPS-vs-CUDA Numerical Parity Comparator):** `compute_mps_cuda_parity(report_a, report_b, tolerance_ml=0.25)` matches overlapping `(case_id, backend)` records across two `HardwareBenchmarkReport` files, reports per-region max and mean absolute volume differences (mL) and `peak_slice_exact_match_rate`, and sets `within_tolerance` accurately.
- **`AC-09` (Standalone Markdown Report & Opt-In README Injection):** `benchmarks/generate_report.py` tolerates partial artifact sets (any non-empty subset of `model_comparison.csv`, `model_comparison_summary.json`, `hardware_*.json`, and optional `agent_eval_summary.json`), writes valid Markdown tables to `results/benchmark_report.md` without modifying [`README.md`](../../README.md) by default, updates only `<!-- BENCHMARK_REPORT_START -->` ... `<!-- BENCHMARK_REPORT_END -->` idempotently when `--update-readme` is passed, and raises `BenchmarkArtifactError` when no benchmark artifacts exist.
- **`AC-10` (Automated Offline Verification):** `pytest tests/test_benchmarks.py -m "not integration" -v` passes 100% offline with zero GPU, zero BraTS data, and zero external network calls, while preserving full pass status of Layer 1's `tests/test_segmenter_contract.py`.

---

## 3. Exact Schemas and Interface Contracts

### Error Hierarchy (`benchmarks/split_utils.py`)
- `BenchmarkError(Exception)`: Root exception for Layer 2 benchmark utilities.
- `SplitConfigError(BenchmarkError, ValueError)`: Invalid `val_fraction` (outside `(0, 1)`), invalid `seed`, or missing `data_root`.
- `InsufficientCasesError(BenchmarkError, ValueError)`: Dataset has too few cases for requested holdout split or `subset_size`.
- `GroundTruthNotFoundError(BenchmarkError, FileNotFoundError)`: Missing `{case_id}-seg.nii.gz` when ground-truth evaluation is required.
- `VLMEndpointError(BenchmarkError, RuntimeError)`: Missing VLM CLI arguments in `full` mode, connection failure, HTTP error, or malformed SSE payload.
- `BenchmarkArtifactError(BenchmarkError, FileNotFoundError)`: Missing, empty, or schema-invalid CSV/JSON benchmark inputs passed to `generate_report.py`.

### Pydantic v2 Schemas

Shared models (`benchmarks/split_utils.py`):

```python
class CaseRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    case_id: str
    case_dir: Path
    seg_path: Optional[Path] = None

class MetricStats(BaseModel):
    model_config = ConfigDict(frozen=True)
    mean: float = Field(allow_inf_nan=False)
    std: float = Field(ge=0.0, allow_inf_nan=False)
    median: float = Field(allow_inf_nan=False)
```

Benchmark A models (`benchmarks/bench_models.py`):

```python
class ModelCaseMetric(BaseModel):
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

class BackendSummary(BaseModel):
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
    model_config = ConfigDict(frozen=True)
    rank: int = Field(ge=1)
    case_id: str
    unet_et_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    segresnet_et_dice: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    delta_et_dice: float = Field(allow_inf_nan=False)
    peak_axial_slice: int = Field(ge=0)
    overlay_path: str

class ModelBenchmarkSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    timestamp_utc: str
    data_root: str
    seed: int
    val_fraction: float
    num_cases: int = Field(ge=1)
    backends: list[BackendSummary]
    failure_cases: list[FailureCaseRecord]
```

CSV column order (`results/model_comparison.csv`): matches `ModelCaseMetric.model_fields.keys()` verbatim.

Benchmark B models (`benchmarks/bench_hardware.py`):

```python
HardwareMode = Literal["seg-only", "full"]

class SystemProfile(BaseModel):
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
```

### Function and CLI Signatures
- **`benchmarks/split_utils.py`:**
  - `discover_brats_cases(data_root: Path = DEFAULT_DATA_ROOT, require_seg: bool = True) -> list[CaseRecord]`
  - `split_holdout_cases(cases: Sequence[CaseRecord], val_fraction: float = 0.2, seed: int = 42) -> tuple[list[CaseRecord], list[CaseRecord]]`
  - `load_validation_split(data_root: Path = DEFAULT_DATA_ROOT, val_fraction: float = 0.2, seed: int = 42, require_seg: bool = True) -> list[CaseRecord]`
  - `load_hardware_subset(data_root: Path = DEFAULT_DATA_ROOT, subset_size: int = 25, val_fraction: float = 0.2, seed: int = 42, require_seg: bool = False) -> list[CaseRecord]`
  - `load_gt_region_masks(seg_path: Path) -> tuple[SegmentationMasks, tuple[float, float, float]]`
  - `summarize_metric(values: Sequence[float]) -> MetricStats`
- **`benchmarks/bench_models.py`:**
  - `evaluate_case_against_gt(bundle: SegmentationBundle, seg_path: Path, params_millions: float) -> ModelCaseMetric`
  - `select_top_failure_cases(rows: Sequence[ModelCaseMetric], top_k: int = 5) -> list[tuple[str, float, float, float]]`
  - `render_failure_comparison_overlay(case_dir: Path, seg_path: Path, unet_masks: SegmentationMasks, segresnet_masks: SegmentationMasks, case_id: str, unet_et_dice: float, segresnet_et_dice: float, output_path: Path) -> Path`
  - `run_model_benchmark(...) -> tuple[list[ModelCaseMetric], ModelBenchmarkSummary]`
  - CLI: `python -m benchmarks.bench_models [--data-root ...] [--backends custom_unet monai_segresnet] [--device auto] [--limit N] [--resume] [--output-csv ...] [--summary-json ...] [--failure-dir ...] [--top-k-failures 5]`
- **`benchmarks/bench_hardware.py`:**
  - `collect_system_profile(profile_name: str, device: str) -> SystemProfile`
  - `query_nvidia_smi_memory_gb() -> Optional[float]`
  - `probe_openai_vlm_stream(endpoint_url: str, model: str, seg_result: SegmentationResult, timeout_sec: float = 120.0, api_key: Optional[str] = None, max_tokens: int = 256) -> VLMRunMetric`
  - `compute_mps_cuda_parity(report_a: HardwareBenchmarkReport, report_b: HardwareBenchmarkReport, tolerance_ml: float = 0.25) -> ParityDiffSummary`
  - `run_hardware_benchmark(...) -> HardwareBenchmarkReport`
  - CLI: `python -m benchmarks.bench_hardware --profile m4_pro [--mode seg-only|full] [--backend monai_segresnet] [--device auto] [--subset-size 25] [--warmup 1] [--vlm-endpoint http://localhost:8080/v1] [--vlm-model medgemma-2-e4b] [--output-json results/hardware_m4_pro.json]`
- **`benchmarks/generate_report.py`:**
  - `load_model_rows(csv_path: Path) -> list[ModelCaseMetric]`
  - `load_hardware_reports(paths: Sequence[Path]) -> list[HardwareBenchmarkReport]`
  - `build_markdown_report(...) -> str`
  - `update_readme_block(readme_path: Path, report_markdown: str) -> Path`
  - `generate_report(...) -> Path`
  - CLI: `python -m benchmarks.generate_report [--results-dir results] [--output results/benchmark_report.md] [--update-readme] [--readme-path README.md]`

### UI and State Requirements
- Headless rendering only: `render_failure_comparison_overlay` uses `matplotlib.figure.Figure` + `FigureCanvasAgg` (matching `src/segmenters/quantify.py`), never requiring a GUI display.
- Flat memory footprint across 270 volumes: `bench_models.py` loads one backend at a time, frees model references and calls `gc.collect()` + `torch.cuda.empty_cache()` / `torch.mps.empty_cache()` between backends, and streams each row to CSV immediately so progress survives interruption.
- Failure-case overlays only re-run inference for the selected top-K cases (default 5) instead of retaining 270 dense 3D boolean masks in RAM.
- All CLI scripts log concise per-case progress (`[i/N] case_id backend ...`) to stdout and exit with non-zero status on invalid config or missing inputs.

---

## 4. Vertical Implementation Slices

### Slice 1: Plan Synthesis and Shared Holdout Split Utilities (2 files)
- **Files:** `docs/plans/layer2-offline-benchmarking-suite.md`, `benchmarks/split_utils.py`
- **Verification Command:**
  ```bash
  python -c "import random; from pathlib import Path; from benchmarks.split_utils import CaseRecord, split_holdout_cases, summarize_metric; cases=[CaseRecord(case_id=f'BraTS-GLI-{i:05d}-100', case_dir=Path(f'/tmp/{i}')) for i in range(100)]; tr, va = split_holdout_cases(cases, 0.2, 42); ref=[c.case_id for c in cases]; random.Random(42).shuffle(ref); assert [c.case_id for c in va] == ref[-20:] and len(tr) == 80; s = summarize_metric([1.0, 2.0, 3.0]); assert s.mean == 2.0 and s.median == 2.0; print('Slice 1 OK:', len(va), s.model_dump_json())"
  ```

### Slice 2: Benchmark A — 270-Case Model Comparison and Failure Overlays (1 file)
- **Files:** `benchmarks/bench_models.py`
- **Verification Command:**
  ```bash
  python -m benchmarks.bench_models --help && python -c "from benchmarks.bench_models import ModelCaseMetric, select_top_failure_cases; print('Slice 2 imports OK')"
  ```

### Slice 3: Benchmark B — Dual-Hardware Profiler and Pluggable OpenAI/`llama.cpp` Probe (1 file)
- **Files:** `benchmarks/bench_hardware.py`
- **Verification Command:**
  ```bash
  python -m benchmarks.bench_hardware --help && python -c "from benchmarks.bench_hardware import collect_system_profile; p = collect_system_profile('local_check', 'cpu'); print('Slice 3 OK:', p.model_dump_json())"
  ```

### Slice 4: Report Generator and Automated Offline Benchmark Test Suite (2 files)
- **Files:** `benchmarks/generate_report.py`, `tests/test_benchmarks.py`
- **Verification Commands:**
  ```bash
  pytest tests/test_benchmarks.py -m "not integration" -v
  pytest tests/test_segmenter_contract.py -m "not integration" -v
  ```
