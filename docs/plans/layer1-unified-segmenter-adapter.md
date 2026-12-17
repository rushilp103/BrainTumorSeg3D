# Layer 1: Unified Segmenter Adapter and Volumetric Quantification

## 1. Objective and Scope Boundaries

Build **Layer 1** of the Phase 2 High-ROI Hybrid Architecture from [`PHASE2_HYBRID_BLUEPRINT.md`](../../PHASE2_HYBRID_BLUEPRINT.md): a single, typed, device-agnostic 3D segmentation and volumetric quantification package (`src/segmenters/`) that wraps both the Phase 1 custom 3D U-Net ([`src/model/model.py`](../../src/model/model.py), [`src/model/brats_unet_mps.pth`](../../src/model/brats_unet_mps.pth)) and MONAI's pretrained `brats_mri_segmentation` (`SegResNet`) bundle behind one swappable `BaseSegmenter` contract.

```mermaid
flowchart TD
    InputDir["BraTS Case Folder (t1n, t1c, t2w, t2f)"] --> Factory["get_segmenter(backend, device)"]
    Factory -->|"custom_unet"| CustomAdapter["CustomUNet3DSegmenter: [t1n, t1c, t2w, t2f] -> Crop -> 128^3 SW -> Uncrop"]
    Factory -->|"monai_segresnet"| MonaiAdapter["MONAISegResNetSegmenter: [t1c, t1n, t2w, t2f] -> RAS/1mm -> SW -> Invertd"]
    CustomAdapter --> CanonicalMasks["Canonical Native-Grid Masks (WT, TC, ET)"]
    MonaiAdapter --> CanonicalMasks
    CanonicalMasks --> Quantify["quantify.py: NIfTI Voxel-to-mL Math & Peak Slice"]
    Quantify --> ResultSchema["SegmentationResult (Pydantic v2 JSON) + Optional PNG Overlay"]
    ResultSchema -->|"Future Plan: Layer 2"| Benchmarks["Offline 270-Case & Hardware Benchmarks"]
    ResultSchema -->|"Future Plan: Layer 3"| LlamaCpp["llama.cpp MedGemma 2 Tool-Calling Agent"]
```

### In-Scope Deliverables
- Synthesize this specification into [`docs/plans/layer1-unified-segmenter-adapter.md`](layer1-unified-segmenter-adapter.md) before writing any Python code.
- Implement typed Pydantic v2 output schemas (`TumorVolumesML`, `SegmentationResult`), internal mask containers (`SegmentationMasks`, `SegmentationBundle`), `BaseSegmenter` ABC, device resolution, and explicit error hierarchy in [`src/segmenters/base.py`](../../src/segmenters/base.py).
- Implement NIfTI voxel-spacing-calibrated volumetric math (mL), zero-tumor-safe `enhancing_to_wt_ratio`, deterministic peak axial slice selection, 3D Dice helper, and headless 2-panel (`t1c` + `t2f`) WT/TC/ET contour overlay PNG rendering in [`src/segmenters/quantify.py`](../../src/segmenters/quantify.py).
- Implement `CustomUNet3DSegmenter` in [`src/segmenters/custom_unet.py`](../../src/segmenters/custom_unet.py) reusing [`src/model/model.py`](../../src/model/model.py) (`build_model()`) and [`src/model/brats_unet_mps.pth`](../../src/model/brats_unet_mps.pth), reproducing [`src/inference/inference.py`](../../src/inference/inference.py) Dice parity and restoring cropped predictions back to the native NIfTI `(H, W, D)` grid.
- Implement `MONAISegResNetSegmenter` in [`src/segmenters/monai_segresnet.py`](../../src/segmenters/monai_segresnet.py) wrapping MONAI's `brats_mri_segmentation` bundle with `[t1c, t1n, t2w, t2f]` channel alignment, composite `[TC, WT, ET]` to canonical `(WT, TC, ET)` mapping, local bundle caching for offline reuse, and spatial inversion (`Invertd`) back to the native NIfTI `(H, W, D)` grid.
- Expose the unified factory `get_segmenter(backend, device, **kwargs)` in [`src/segmenters/__init__.py`](../../src/segmenters/__init__.py).
- Update [`requirements.txt`](../../requirements.txt) with `pydantic>=2.0.0`, `psutil>=5.9.0`, and `pytest>=8.0.0`.
- Add fast synthetic unit tests and optional real-data integration parity tests in [`tests/test_segmenter_contract.py`](../../tests/test_segmenter_contract.py).

### Out-of-Scope Non-Goals
- Modifying any existing Phase 1 scripts (`src/model/model.py`, `src/data/dataset.py`, `src/training/train.py`, `src/inference/inference.py`, `src/data/data_loader.py`, `src/data/download_brats.py`, `src/inference/predicted-masks.py`).
- Retraining or fine-tuning either 3D segmentation model.
- Implementing Layer 2 offline benchmarking scripts (`benchmarks/split_utils.py`, `benchmarks/bench_models.py`, `benchmarks/bench_hardware.py`, `benchmarks/generate_report.py`) — deferred to a dedicated Layer 2 plan.
- Implementing Layer 3 `llama.cpp` MedGemma 2 client, tool harness, prompt templates, or deterministic faithfulness verifier (`src/agent/`) — deferred to a dedicated Layer 3 plan.
- Updating [`README.md`](../../README.md) with benchmark tables or figures.

---

## 2. Numbered Acceptance Criteria

- **`AC-01` (Swappable Factory & Device Resolution):** `get_segmenter(backend, device="auto")` returns a loaded `BaseSegmenter` instance for `"custom_unet"` and `"monai_segresnet"`; `"auto"` resolves to `cuda` > `mps` > `cpu`; unknown backends raise `UnsupportedBackendError`; requesting an unavailable accelerator raises `InvalidDeviceError`.
- **`AC-02` (Schema & JSON Contract for `llama.cpp`):** Calling `predict(case_dir)` returns a Pydantic v2 `SegmentationResult` containing `case_id`, `backend`, `device`, `volumes_ml` (`WT`, `TC`, `ET`, `ED` >= 0.0), `enhancing_to_wt_ratio` (>= 0.0), `voxel_spacing_mm`, `volume_shape`, `peak_axial_slice`, `inference_time_sec`, `peak_memory_gb`, and `overlay_path`, and `result.model_dump_json()` produces valid JSON with no NaN/Inf values.
- **`AC-03` (Optional Ground-Truth Tolerance):** `predict(case_dir)` succeeds on any BraTS patient folder containing only the 4 MRI modalities (`t1n`, `t1c`, `t2w`, `t2f`) without requiring `seg.nii.gz`, and raises `CaseNotFoundError` if any required modality is missing or `ModalityShapeMismatchError` if their 3D shapes differ.
- **`AC-04` (NIfTI Volumetric Math & Edge-Case Guards):** Given voxel zooms `(dx, dy, dz)` in mm from `nibabel.load(...).header.get_zooms()[:3]`, `compute_volumes_ml` computes `V_M = (dx * dy * dz / 1000.0) * count(M)` accurately to `1e-6`, sets `ED = max(0.0, WT - TC)`, and returns `enhancing_to_wt_ratio == 0.0` (no `ZeroDivisionError`) and `peak_axial_slice == D // 2` when `WT` is empty.
- **`AC-05` (Native-Grid Coordinate Alignment):** Both `CustomUNet3DSegmenter.predict_with_masks()` and `MONAISegResNetSegmenter.predict_with_masks()` return boolean `wt`, `tc`, and `et` masks whose shape equals the native NIfTI `(H, W, D)` volume shape of `t1c.nii.gz` (matching `seg.nii.gz` voxel-for-voxel).
- **`AC-06` (Phase 1 Numerical Parity):** `CustomUNet3DSegmenter` reproduces [`src/inference/inference.py`](../../src/inference/inference.py) `WT`, `TC`, and `ET` Dice scores within `1e-4` across 5 validation cases drawn from the exact `seed=42`, `val_fraction=0.2` holdout split of `data/training_data1_v2/`.
- **`AC-07` (MONAI Channel & Output Mapping):** `MONAISegResNetSegmenter` stacks modalities in `[t1c, t1n, t2w, t2f]` order, maps bundle sigmoid channels `[0: TC, 1: WT, 2: ET]` to canonical `(WT, TC, ET)` masks, caches bundle weights locally under `./models/bundles` so subsequent runs work offline, and produces valid positive WT/TC/ET Dice on a BraTS holdout case.
- **`AC-08` (Peak-Slice Contour Overlay Artifact):** Calling `predict(case_dir, save_overlay=True, overlay_dir=out_dir)` renders a non-empty PNG file at `result.overlay_path` showing the axial `t1c` and `t2f` slices at `peak_axial_slice` with color-coded `WT`, `TC`, and `ET` contours using a headless Matplotlib backend; when `save_overlay=False`, `result.overlay_path` is `None`.
- **`AC-09` (Lifecycle & Memory/Latency Instrumentation):** Calling `predict()` before `load_model()` raises `ModelNotLoadedError`; loaded predictions report non-negative `inference_time_sec` (wall-clock seconds with GPU/MPS sync) and `peak_memory_gb` (`cuda` max allocated, `mps` allocated / RSS fallback, or `cpu` RSS).
- **`AC-10` (Automated Unit Verification):** `pytest tests/test_segmenter_contract.py -m "not integration"` passes 100% offline using synthetic NIfTI fixtures without requiring GPU hardware, BraTS data, or network access.

---

## 3. Exact Schemas and Interface Contracts

### Pydantic v2 Models and Data Containers (`src/segmenters/base.py`)

```python
BackendName = Literal["custom_unet", "monai_segresnet"]

class TumorVolumesML(BaseModel):
    model_config = ConfigDict(frozen=True)
    WT: float = Field(ge=0.0, description="Whole Tumor volume in mL")
    TC: float = Field(ge=0.0, description="Tumor Core volume in mL")
    ET: float = Field(ge=0.0, description="Enhancing Tumor volume in mL")
    ED: float = Field(ge=0.0, description="Edema volume (max(0, WT - TC)) in mL")

class SegmentationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    case_id: str
    backend: BackendName
    device: str
    volumes_ml: TumorVolumesML
    enhancing_to_wt_ratio: float = Field(ge=0.0)
    voxel_spacing_mm: tuple[float, float, float]
    volume_shape: tuple[int, int, int]
    peak_axial_slice: int = Field(ge=0)
    inference_time_sec: float = Field(ge=0.0)
    peak_memory_gb: float = Field(ge=0.0)
    overlay_path: Optional[str] = None

@dataclass(frozen=True)
class SegmentationMasks:
    wt: np.ndarray  # dtype=bool, shape=(H, W, D) in native NIfTI grid
    tc: np.ndarray  # dtype=bool, shape=(H, W, D) in native NIfTI grid
    et: np.ndarray  # dtype=bool, shape=(H, W, D) in native NIfTI grid

@dataclass(frozen=True)
class SegmentationBundle:
    result: SegmentationResult
    masks: SegmentationMasks
```

Serialized JSON shape produced by `SegmentationResult.model_dump(mode="json")` (consumed by Layer 3 `llama.cpp` tool responses):

```json
{
  "case_id": "BraTS-GLI-00009-100",
  "backend": "monai_segresnet",
  "device": "mps",
  "volumes_ml": {"WT": 84.312, "TC": 31.45, "ET": 19.82, "ED": 52.862},
  "enhancing_to_wt_ratio": 0.2351,
  "voxel_spacing_mm": [1.0, 1.0, 1.0],
  "volume_shape": [240, 240, 155],
  "peak_axial_slice": 78,
  "inference_time_sec": 4.128,
  "peak_memory_gb": 2.14,
  "overlay_path": null
}
```

### Abstract Base Class, Factory, and Utility Signatures

- **`BaseSegmenter(ABC)` in `src/segmenters/base.py`:**
  - Class attributes: `backend_name: ClassVar[BackendName]`, `modality_order: ClassVar[tuple[str, str, str, str]]`
  - `load_model(self, device: str = "auto") -> None`
  - `predict(self, case_dir: Path, save_overlay: bool = False, overlay_dir: Optional[Path] = None) -> SegmentationResult`
  - `predict_with_masks(self, case_dir: Path, save_overlay: bool = False, overlay_dir: Optional[Path] = None) -> SegmentationBundle`
  - `parameter_count(self) -> int`
  - Helper `resolve_device(device: str = "auto") -> torch.device`
  - Helper `resolve_case_modalities(case_dir: Path, modality_order: tuple[str, ...]) -> tuple[str, dict[str, Path]]`
- **Quantification & Rendering in `src/segmenters/quantify.py`:**
  - `read_nifti_geometry(nifti_path: Path) -> tuple[tuple[int, int, int], tuple[float, float, float]]`
  - `compute_volumes_ml(wt: np.ndarray, tc: np.ndarray, et: np.ndarray, voxel_spacing_mm: tuple[float, float, float]) -> TumorVolumesML`
  - `compute_enhancing_to_wt_ratio(volumes_ml: TumorVolumesML) -> float`
  - `find_peak_axial_slice(wt_mask: np.ndarray) -> int`
  - `compute_region_dice(pred: np.ndarray, gt: np.ndarray) -> float`
  - `render_peak_slice_overlay(t1c_volume: np.ndarray, t2f_volume: np.ndarray, masks: SegmentationMasks, peak_axial_slice: int, case_id: str, backend: str, output_path: Path) -> Path`
- **Backend Constructors & Factory:**
  - `CustomUNet3DSegmenter(checkpoint_path: Path = Path("src/model/brats_unet_mps.pth"), roi_size: tuple[int, int, int] = (128, 128, 128), sw_overlap: float = 0.25, sw_batch_size: int = 1, prob_threshold: float = 0.5)` in `src/segmenters/custom_unet.py`
  - `MONAISegResNetSegmenter(bundle_dir: Path = Path("models/bundles"), bundle_name: str = "brats_mri_segmentation", roi_size: tuple[int, int, int] = (240, 240, 160), sw_overlap: float = 0.5, sw_batch_size: int = 1, prob_threshold: float = 0.5, download_if_missing: bool = True)` in `src/segmenters/monai_segresnet.py`
  - `get_segmenter(backend: BackendName, device: str = "auto", **kwargs: Any) -> BaseSegmenter` in `src/segmenters/__init__.py`

### Error Semantics
- `SegmenterError(Exception)`: Root package exception.
- `UnsupportedBackendError(SegmenterError, ValueError)`: Unrecognized `backend` name passed to `get_segmenter`.
- `InvalidDeviceError(SegmenterError, ValueError)`: Invalid device spec or requested `cuda`/`mps` not available on host.
- `ModelNotLoadedError(SegmenterError, RuntimeError)`: `predict`, `predict_with_masks`, or `parameter_count` invoked before `load_model`.
- `CaseNotFoundError(SegmenterError, FileNotFoundError)`: Missing `case_dir` or missing required `{case_id}-{t1n,t1c,t2w,t2f}.nii.gz` file.
- `ModalityShapeMismatchError(SegmenterError, ValueError)`: The 4 loaded modality volumes do not share identical `(H, W, D)` dimensions.
- `WeightsLoadError(SegmenterError, RuntimeError)`: Checkpoint file missing/corrupt or MONAI bundle download/load failure.

### UI and State Requirements
- Headless execution only: `src/segmenters/quantify.py` uses Matplotlib's non-interactive `Figure` / `FigureCanvasAgg` API (`matplotlib.figure.Figure`) so overlay rendering never requires an X11/macOS GUI display.
- Explicit model lifecycle state: `_model: Optional[torch.nn.Module]` and `_device: Optional[torch.device]` initialized to `None` until `load_model(device)` succeeds; `predict()` and `predict_with_masks()` are stateless across cases, execute under `torch.inference_mode()`, and synchronize the active accelerator before reading timers and peak memory.
- Bundle cache directory `models/bundles/` stays outside git tracking so downloaded weights do not bloat the repository.

---

## 4. Vertical Implementation Slices

### Slice 1: Core Contracts, Exceptions, and Physical Quantification (3 files)
- **Files:** `requirements.txt`, `src/segmenters/base.py`, `src/segmenters/quantify.py`
- **Verification Command:**
  ```bash
  python -c "import numpy as np; from src.segmenters.quantify import compute_volumes_ml, compute_enhancing_to_wt_ratio, find_peak_axial_slice; wt=np.zeros((8,8,8),bool); wt[1:3,1:3,4]=True; vols=compute_volumes_ml(wt, wt, np.zeros_like(wt), (1.0,1.0,2.0)); assert vols.WT == 0.008 and vols.ED == 0.0 and compute_enhancing_to_wt_ratio(vols) == 0.0 and find_peak_axial_slice(wt) == 4; print('Slice 1 OK:', vols.model_dump_json())"
  ```

### Slice 2: `CustomUNet3DSegmenter` Adapter and Factory Bootstrap (2 files)
- **Files:** `src/segmenters/custom_unet.py`, `src/segmenters/__init__.py`
- **Verification Command:**
  ```bash
  python -c "import sys; sys.path.insert(0, 'src/data'); from pathlib import Path; import nibabel as nib; from src.data.dataset import DATA_ROOT, build_data_list, split_holdout_data_list; from src.segmenters import get_segmenter; from src.segmenters.quantify import compute_region_dice; _, val = split_holdout_data_list(build_data_list(DATA_ROOT), 0.2, 42); seg = get_segmenter('custom_unet', device='auto'); b = seg.predict_with_masks(Path(val[0]['label']).parent, save_overlay=True, overlay_dir=Path('results/tmp_verify')); gt = nib.load(val[0]['label']).get_fdata(); print(b.result.model_dump_json(), 'WT_Dice:', round(compute_region_dice(b.masks.wt, gt > 0), 4))"
  ```

### Slice 3: `MONAISegResNetSegmenter` Adapter and Full Factory Wiring (2 files)
- **Files:** `src/segmenters/monai_segresnet.py`, `src/segmenters/__init__.py`
- **Verification Command:**
  ```bash
  python -c "import sys; sys.path.insert(0, 'src/data'); from pathlib import Path; import nibabel as nib; from src.data.dataset import DATA_ROOT, build_data_list, split_holdout_data_list; from src.segmenters import get_segmenter; from src.segmenters.quantify import compute_region_dice; _, val = split_holdout_data_list(build_data_list(DATA_ROOT), 0.2, 42); seg = get_segmenter('monai_segresnet', device='auto'); b = seg.predict_with_masks(Path(val[0]['label']).parent, save_overlay=True, overlay_dir=Path('results/tmp_verify')); gt = nib.load(val[0]['label']).get_fdata(); assert b.masks.wt.shape == gt.shape; print(b.result.model_dump_json(), 'WT_Dice:', round(compute_region_dice(b.masks.wt, gt > 0), 4))"
  ```

### Slice 4: Automated Contract and Parity Test Suite (1 file)
- **Files:** `tests/test_segmenter_contract.py`
- **Verification Commands:**
  ```bash
  pytest tests/test_segmenter_contract.py -m "not integration" -v
  pytest tests/test_segmenter_contract.py -m integration -v
  ```
