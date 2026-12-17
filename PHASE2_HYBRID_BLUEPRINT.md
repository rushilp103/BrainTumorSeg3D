# BrainTumorSeg3D — Phase 2: High-ROI Hybrid Architecture Blueprint

## 1. Executive Overview

### What Is the High-ROI Hybrid?
Phase 1 of **BrainTumorSeg3D** established a complete 3D multi-modal MRI segmentation pipeline trained from scratch on 1,350 BraTS GLI scans (Apple Silicon MPS), overcoming background class-imbalance collapse to achieve a **0.882 Whole Tumor (WT) Dice** score (with **0.619 Tumor Core [TC]** and **0.627 Enhancing Tumor [ET]** on the 270-case holdout split).

**Phase 2 (The High-ROI Hybrid)** evolves this repository from a standalone training project into a **modular, auditable compound clinical AI system** without requiring weeks of retraining. It combines two complementary capabilities behind a single unified software interface:

1. **Apples-to-Apples 3D Segmentation Benchmarking:** Wraps the custom-trained 3D U-Net alongside MONAI's pretrained BraTS `SegResNet` bundle behind a swappable `Segmenter` interface, running an inference-only benchmark across all 270 held-out volumes to quantify accuracy-vs-compute trade-offs and failure modes.
2. **Local Agentic Tool-Calling & Cross-Hardware Profiling:** Exposes the swappable 3D segmenters as native callable tools for a local **MedGemma 2 E4B** vision-language model. MedGemma 2 invokes the 3D network, receives NIfTI-calibrated physical tumor volumes ($\text{mL}$) and a peak-slice overlay, and generates a grounded structured summary—verified by a deterministic numerical-faithfulness gate and profiled across **Apple Silicon (M4 Pro, 24 GB Unified)** vs. **CUDA Workstation (Ryzen 9 9950X3D + RTX 5080 + 96 GB DDR5)**.

### Why This Architecture Works
* **Right Tool for the Right Job:** MedGemma 2 is a text-output vision-language model and cannot natively output dense 3D voxel segmentation masks. Pairing it with a specialized 3D volumetric network demonstrates mature systems engineering: spatial voxel math stays in the 3D CNN, while orchestration and clinical synthesis live in the VLM.
* **Privacy-Preserving Local Deployment:** Hospital and clinical research environments frequently prohibit sending PHI/DICOM/NIfTI data to cloud APIs. Profiling an offline compound pipeline across unified-memory edge hardware and discrete-VRAM workstations directly mirrors real-world deployment constraints.
* **Auditable Reliability:** Treating the VLM as a testable component—enforcing automated checks for tool-call accuracy and zero numerical hallucination—elevates the project from an LLM demo to a verified biomedical AI system.

---

## 2. End-to-End System Architecture

All Phase 2 components share one core contract: a standardized `SegmentationResult` produced by the **Layer 1 Unified Segmenter Adapter**. This prevents duplicated preprocessing logic and guarantees that the offline benchmark (Path A) and the live MedGemma 2 agent (Path B) execute identical 3D inference code.

```text
                [BraTS Patient Folder: t1n, t1c, t2w, t2f, (seg)]
                                        │
                                        ▼
        ┌───────────────────────────────────────────────────────────────┐
        │             LAYER 1: Unified Segmenter Adapter                │
        │  • Swappable backend: "custom_unet" | "monai_segresnet"       │
        │  • Aligns modality channel order & output label schemas       │
        │  • Device-agnostic sliding-window 3D inference (MPS / CUDA)   │
        │  • NIfTI voxel-spacing calibration -> physical volumes (mL)   │
        │  • Renders peak axial MRI slice with WT/TC/ET contours        │
        └───────────────────────────────┬───────────────────────────────┘
                                        │
                        Standardized SegmentationResult
                      (WT/TC/ET masks, volumes_ml, latency,
                       peak_memory_gb, peak_slice_png_path)
                                        │
                  ┌─────────────────────┴─────────────────────┐
                  │                                           │
                  ▼                                           ▼
┌───────────────────────────────────────┐   ┌───────────────────────────────────────┐
│   LAYER 2 (Path A): Offline Bench     │   │  LAYER 3 (Path B): MedGemma 2 Agent   │
│                                       │   │                                       │
│ 1. Model Bench (RTX 5080, 270 cases)  │   │ 1. Local VLM Server (Ollama/LiteRT)   │
│    • Custom 3D U-Net vs. SegResNet    │   │    • Quantized MedGemma 2 E4B (~4-5GB)│
│    • WT / TC / ET Dice, VRAM, sec/vol │   │    • Native tool calling enabled      │
│    • Worst-case failure extraction    │   │ 2. Tool Execution & Grounding         │
│                                       │   │    • Calls analyze_brats_case()       │
│ 2. Hardware Bench (25–50 cases)       │   │    • Synthesizes structured report    │
│    • M4 Pro (24GB) vs. RTX 5080 (16GB)│   │ 3. Deterministic Faithfulness Gate    │
│    • U-Net latency, TTFT, tok/s, RAM  │   │    • Verifies tool-call validity      │
│    • Optional: 26B MoE (96GB DDR5)    │   │    • Checks all mL digits (±0.1 mL)   │
└───────────────────────────────────────┘   └───────────────────────────────────────┘
```

---

## 3. Layer-by-Layer Deep Dive

### Layer 1: Unified `Segmenter` Adapter & Volumetric Quantification

#### Purpose
Abstract away architectural and schema differences between 3D segmentation models so that downstream benchmarking and agentic tool calling consume one clean, typed Python contract.

#### Critical Schema Mismatches Handled by Layer 1
Your custom 3D U-Net and MONAI's pretrained `brats_mri_segmentation` bundle (`SegResNet`) are **not** drop-in compatible. Layer 1 isolates these differences inside each backend class:

| Dimension | `CustomUNet3D` (Phase 1) | `MONAISegResNet` (Pretrained Bundle) |
| :--- | :--- | :--- |
| **Input Modality Order** | `[t1n, t1c, t2w, t2f]` (`T1, T1Gd, T2, FLAIR`) | `[t1c, t1n, t2w, t2f]` (`T1Gd, T1, T2, FLAIR`) |
| **Output Channels (3)** | Atomic: `0: NCR`, `1: ED`, `2: ET` | Composite: `0: TC`, `1: WT`, `2: ET` |
| **Region Derivation** | `WT = ch0 \| ch1 \| ch2`<br>`TC = ch0 \| ch2`<br>`ET = ch2` | `TC = ch0`<br>`WT = ch1`<br>`ET = ch2` |
| **Sliding Window ROI** | `(128, 128, 128)`, `overlap=0.25` | Bundle default (`(240, 240, 160)` or `(128, 128, 128)`), `overlap=0.5` |
| **Weights Source** | Local `./brats_unet_mps.pth` | Auto-downloaded via `monai.bundle.download("brats_mri_segmentation")` |

#### What Layer 1 Must Contain
1. **`BaseSegmenter` Abstract Interface (`src/segmenters/base.py`)**
   * `load_model(device: str)` — Device-agnostic weight loading (`map_location=device`) supporting `cuda`, `mps`, and `cpu`.
   * `predict(case_dir: Path, save_overlay: bool = False) -> SegmentationResult` — Runs preprocessing, sliding-window inference, post-processing (`sigmoid` + threshold $0.5$), timing, and peak memory capture.
2. **Standardized Output Schema (`SegmentationResult` Pydantic Model)**
   * `case_id: str`, `backend: str`, `device: str`
   * `volumes_ml: dict[str, float]` — Physical volumes for `WT`, `TC`, `ET`, and `ED` ($\text{WT} - \text{TC}$).
   * `enhancing_to_wt_ratio: float` — $\frac{V_{\text{ET}}}{V_{\text{WT}}}$ (guarded against division by zero when $V_{\text{WT}} = 0$).
   * `voxel_spacing_mm: tuple[float, float, float]` — Extracted directly from NIfTI `header.get_zooms()`.
   * `peak_axial_slice: int` — The $z$-index containing the maximum 2D Whole Tumor cross-sectional area.
   * `inference_time_sec: float` & `peak_memory_gb: float`
   * `overlay_path: Optional[str]` — Path to a rendered PNG of the peak axial `t1c` and `t2f` slices with color-coded `WT`, `TC`, and `ET` contours.
3. **Physical Volumetric Math (`src/segmenters/quantify.py`)**
   * Given voxel dimensions $(\Delta x, \Delta y, \Delta z)$ in millimeters from `nibabel.load(path).header.get_zooms()[:3]`, each voxel's volume in $\text{mL}$ ($\text{cm}^3$) is:
     $$V_{\text{voxel}} = \frac{\Delta x \cdot \Delta y \cdot \Delta z}{1000}$$
   * For any binary mask $M \in \{0, 1\}^{H \times W \times D}$, physical volume is:
     $$V_{M} = V_{\text{voxel}} \cdot \sum_{i,j,k} M_{i,j,k}$$

---

### Layer 2: Offline Model & Cross-Hardware Benchmarking Suite

#### Purpose
Produce rigorous, reproducible quantitative evidence answering two distinct engineering questions:
1. **Model Quality:** How does a 30-epoch custom 3D U-Net trained on a laptop compare against a pretrained BraTS-winning `SegResNet` on the exact same 270-case holdout split?
2. **Systems Performance:** What are the latency, throughput, and memory trade-offs of running the complete compound pipeline on unified-memory Apple Silicon versus a discrete CUDA workstation?

#### Benchmark A: 270-Case Model Comparison (`benchmarks/bench_models.py`)
* **Dataset Split:** Exact 20% validation holdout (`seed=42`, 270 cases from `training_data1_v2`) matching Phase 1's `inference.py`.
* **Execution:** Run on the RTX 5080 workstation (inference-only, no retraining).
* **Logged Metrics (per case & aggregated mean/std/median):**
  * 3D Dice Similarity Coefficient for `WT`, `TC`, and `ET`.
  * Absolute volume error ($\text{mL}$) against ground-truth `seg.nii.gz` masks.
  * Parameter count (M), peak VRAM (GB), and mean inference latency (sec/volume).
* **Failure-Mode Analysis:** Automatically export the top 5 cases with the largest $\Delta \text{Dice}_{\text{ET}}$ between `MONAISegResNet` and `CustomUNet3D`, saving side-by-side peak-slice overlays to `results/failure_cases/` for visual documentation in the README.

#### Benchmark B: Dual-Hardware Systems Profiling (`benchmarks/bench_hardware.py`)
* **Dataset Subset:** Deterministic 25-case (or 50-case) subset drawn from the 270-case validation split.
* **Standardized Runtime:** Both machines run the **exact same quantized MedGemma 2 E4B model** (4-bit/mixed-precision GGUF via Ollama or `.litertlm` via LiteRT-LM, ~4–5 GB footprint) so both the 3D segmenter and VLM fit simultaneously in memory without macOS swap or PCIe thrashing.
* **Hardware Matrix:**

| System | 3D Segmenter Backend | MedGemma 2 E4B Runtime | Optional Bonus Run |
| :--- | :--- | :--- | :--- |
| **MacBook Pro (M4 Pro, 24 GB Unified)** | PyTorch `mps` | Ollama / LiteRT-LM (Metal) | — |
| **Desktop (9950X3D + RTX 5080 16 GB + 96 GB DDR5)** | PyTorch `cuda` (AMP) | Ollama / LiteRT-LM (CUDA) | **MedGemma 2 26B MoE** (attention/KV on 5080, inactive experts in 96 GB DDR5) |

* **Logged Systems Metrics:**
  * 3D segmentation latency (sec/volume) + MPS-vs-CUDA numerical parity check.
  * VLM Time-to-First-Token (`TTFT`, ms) and decode throughput (`tokens/sec`).
  * Peak memory footprint (`torch.cuda.max_memory_allocated()` + `nvidia-smi` on CUDA; `torch.mps.current_allocated_memory()` + `psutil` RSS on macOS).
  * End-to-end wall-clock case turnaround (sec).

---

### Layer 3: Local MedGemma 2 Agent & Deterministic Faithfulness Verification

#### Purpose
Demonstrate a production-minded compound clinical AI workflow where a foundation medical VLM orchestrates a specialist 3D vision model and is held to strict, automated accuracy gates.

#### How the Agentic Workflow Executes (`src/agent/`)
1. **Local Model Client (`src/agent/client.py`):** Connects to the local Ollama (`http://localhost:11434/v1`) or LiteRT-LM OpenAI-compatible endpoint with tool-calling enabled and deterministic decoding (`temperature=0.0`).
2. **Registered Tool (`src/agent/tools.py`):** Exposes `analyze_brats_case(case_id: str, backend: str = "monai_segresnet") -> dict`. When MedGemma 2 emits a tool call, the harness invokes Layer 1's `Segmenter`, serializes the `SegmentationResult` to compact JSON (physical volumes in $\text{mL}$, enhancing ratio, voxel spacing, peak slice index), and returns it as the tool response.
3. **Structured Clinical Research Summary (`src/agent/prompts.py`):** Instructs MedGemma 2 to output a concise, structured JSON/Markdown research summary (explicitly marked *for research use only — not for clinical diagnosis*) containing:
   * Quantitative tumor burden breakdown (`WT`, `TC`, `ET`, `ED` in $\text{mL}$).
   * Enhancing-to-whole-tumor fraction (%).
   * Qualitative imaging characterization grounded strictly in the tool output (and optionally the peak axial slice overlay).
4. **Deterministic Verification Gate (`src/agent/verifier.py`):** Runs automatically over every generated report in the benchmark subset and computes two hard pass/fail metrics:
   * **Tool-Call Accuracy (%):** Verifies that MedGemma 2 invoked `analyze_brats_case` on the first turn with the exact requested `case_id` and valid schema arguments.
   * **Numerical Faithfulness / Zero-Hallucination Rate (%):** Parses every volumetric figure and percentage from MedGemma 2's final output and asserts that each matches the Layer 1 JSON payload within rounding tolerance ($\pm 0.1\text{ mL}$ and $\pm 0.2\%$), flagging any fabricated or misquoted digits as a hard failure.

---

## 4. Exact Repository & File Structure

All existing Phase 1 scripts remain intact at the repository root to preserve backward compatibility with the original training and evaluation instructions. Phase 2 introduces cleanly separated `src/`, `benchmarks/`, `results/`, and `tests/` directories.

```text
BrainTumorSeg3D/
├── README.md                           # Updated with Phase 2 architecture, tables & plots
├── PHASE2_HYBRID_BLUEPRINT.md          # This architectural specification
├── requirements.txt                    # Updated with pydantic, openai/ollama, nibabel, etc.
│
├── # --- Existing Phase 1 Core (Preserved Untouched) ---
├── download_brats.py                   # Synapse BraTS GLI bulk downloader
├── data_loader.py                      # Initial NiBabel exploration & visualization
├── dataset.py                          # MONAI Dataset & DataLoader (128^3 patches)
├── model.py                            # Custom 3D U-Net + Sigmoid DiceCELoss
├── train.py                            # Apple Silicon MPS training loop + W&B logging
├── inference.py                        # Original Phase 1 270-case holdout evaluator
├── brats_unet_mps.pth                  # Trained Phase 1 3D U-Net weights (gitignored/LFS)
│
├── # --- Phase 2: Modular Application Package ---
├── src/
│   ├── __init__.py
│   ├── segmenters/                     # LAYER 1: Unified 3D Segmentation & Quantification
│   │   ├── __init__.py                 # Factory: get_segmenter(backend, device)
│   │   ├── base.py                     # BaseSegmenter ABC & SegmentationResult schema
│   │   ├── custom_unet.py              # Adapter for Phase 1 model.py + brats_unet_mps.pth
│   │   ├── monai_segresnet.py          # Adapter for MONAI brats_mri_segmentation bundle
│   │   └── quantify.py                 # NIfTI voxel-to-mL math & peak-slice PNG overlay
│   │
│   └── agent/                          # LAYER 3: MedGemma 2 Tool-Calling & Verification
│       ├── __init__.py
│       ├── client.py                   # Local Ollama / LiteRT-LM OpenAI-compatible client
│       ├── tools.py                    # Tool JSON schema & analyze_brats_case() executor
│       ├── prompts.py                  # System prompt & structured report schema
│       ├── runner.py                   # End-to-end CLI entrypoint for a single patient
│       └── verifier.py                 # Deterministic tool-call & numerical faithfulness gate
│
├── # --- Phase 2: Reproducible Benchmarks ---
├── benchmarks/                         # LAYER 2: Offline Model & Hardware Profiling
│   ├── split_utils.py                  # Shared seed=42 270-case split & 25-case subset loader
│   ├── bench_models.py                 # 270-case Dice / VRAM / latency: U-Net vs SegResNet
│   ├── bench_hardware.py               # Dual-rig profiler: M4 Pro vs RTX 5080 (+ 26B MoE)
│   └── generate_report.py              # Aggregates CSV/JSON into README Markdown tables
│
├── # --- Generated Artifacts (Tracked Summaries, Ignored Heavy Raw Logs) ---
├── results/
│   ├── model_comparison.csv            # Per-case 270-volume Dice & latency metrics
│   ├── hardware_m4_pro.json            # M4 Pro (24 GB) profiling output
│   ├── hardware_rtx5080.json           # RTX 5080 (16 GB + 96 GB DDR5) profiling output
│   ├── agent_eval_summary.json         # Tool-call accuracy & numerical faithfulness stats
│   └── failure_cases/                  # Side-by-side peak-slice PNGs for README
│
├── # --- Automated Unit & Contract Tests ---
├── tests/
│   ├── test_segmenter_contract.py      # Verifies channel alignment & mL math on dummy tensors
│   └── test_verifier.py                # Unit tests for numerical hallucination detection
│
└── data/                               # Gitignored BraTS GLI NIfTI dataset
    └── training_data1_v2/
```

---

## 5. Implementation Roadmap

Execute the build in four sequential milestones so every layer is verified before the next one depends on it:

1. **Milestone 1 — Layer 1 Adapter & Parity Check:**
   * Implement `src/segmenters/` (`base.py`, `custom_unet.py`, `monai_segresnet.py`, `quantify.py`).
   * Verify `CustomUNet3D` reproduces the exact Phase 1 Dice scores on 5 sample cases on both MPS and CUDA.
   * Verify `MONAISegResNet` downloads cleanly, aligns `[t1c, t1n, t2w, t2f]` channels, and outputs valid `WT/TC/ET` masks and $\text{mL}$ volumes.
2. **Milestone 2 — 270-Case Model Benchmark (RTX 5080):**
   * Run `benchmarks/bench_models.py` across the full 270-case holdout split.
   * Export `results/model_comparison.csv` and top-5 failure-case overlays.
3. **Milestone 3 — Layer 3 MedGemma 2 Agent & Verifier:**
   * Pull quantized MedGemma 2 E4B locally (Ollama or LiteRT-LM).
   * Implement `src/agent/` (`client.py`, `tools.py`, `prompts.py`, `runner.py`, `verifier.py`) and pass all unit tests in `tests/test_verifier.py`.
4. **Milestone 4 — Dual-Hardware Benchmark & Documentation:**
   * Run `benchmarks/bench_hardware.py` on the **24 GB M4 Pro** and the **9950X3D + RTX 5080** desktop (plus optional 26B MoE run).
   * Run `benchmarks/generate_report.py` to populate the final tables in `README.md`.