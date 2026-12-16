# Industrial Defect ONNX Inspector

[![CI](https://github.com/mu-zho/industrial-defect-onnx-inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/industrial-defect-onnx-inspector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Quality engineers can inspect surface defects and compare 3-zone AOI triage policies across **15 MVTec AD lines** (`3,629` `train/good` + `1,725` test images). The distilled `MobileNetV2` FP32 student reaches **82.58% Macro Image AUROC** (`+2.32 pts` vs No-KD) and **87.35% Overall Pixel AUROC** (`+9.86 pts` vs Teacher), while head-only mixed-precision INT8 (`3.49 MB`, locally calibrated on `15` normal test images for diagnostic comparison) runs warm `session.run()` at **17.73 ms p95** on Intel i5-9300H CPU and FP32 holdout triage cuts batch cost by **46.67%** vs fixed `0.50`; see [`reports/metrics_summary.json`](reports/metrics_summary.json) and [`docs/Industrial_Defect_ONNX_Inspector_Case_Study.pdf`](docs/Industrial_Defect_ONNX_Inspector_Case_Study.pdf).

**Live Demo:** [Open Industrial Defect ONNX Workbench](https://industrial-defect-onnx-inspector.streamlit.app/) | [View 9-Slide Case Study PDF](docs/Industrial_Defect_ONNX_Inspector_Case_Study.pdf)

---

## Business Impact & Executive Summary

Automated Optical Inspection (AOI) lines face asymmetric error economics: shipping a defective part (`$120` field escape) costs `15x` more than scrapping a good unit (`$8` false scrap), while GPU-heavy anomaly teachers (`109.13 MB`, `118.41 ms p95` on CPU) violate edge `25 ms` cycle budgets. Evaluating across **1,725 unseen MVTec AD test images** (`467` good, `1,258` defective) and a **60-sample holdout quantization parity suite** on an Intel Core i5-9300H (8 GB RAM) edge host demonstrates:

| Model Configuration | Eval Scope | Size (MB) | Full-Test Img AUROC | Full-Test Pix AUROC | Diag. AUROC (n=60) | Spearman rho (n=60) | Warm CPU p50 / p95 (ms) | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Teacher WRN-50-2 FP32** | `1,725` unseen test | `109.13` | `85.94%` | `77.49%` | `-` | `-` | `103.47 / 118.41` | `1.00x` |
| **2. Student MNV2 No-KD FP32** | `1,725` unseen test | `3.82` | `80.26%` | `85.59%` | `-` | `-` | `12.89 / 17.01` | `6.96x` |
| **3. Student MNV2 KD FP32** | `1,725` unseen test | `3.82` | **`82.58%`** | **`87.35%`** | `73.63%` | `1.00000` | `14.81 / 24.09` | `4.91x` |
| **4. Naive Full Static INT8 (A8W8)** | `1,725` unseen test | `1.38` | `61.83%` | `59.30%` | `62.07%` | `-0.02133` | `7.02 / 9.00` | `13.15x` |
| **5. Root-Cause A16W8 Static QDQ** | `60` diagnostic parity | `1.42` | `-` | `-` | `73.63%` | `0.96154` | `36.65 / 79.36` | `1.49x` |
| **6. Champion Mixed-Precision INT8** | `60` diagnostic parity | **`3.49`** | `-` | `-` | **`73.63%`** | **`0.99983`** | **`15.65 / 17.73`** | **`6.68x`** |

> **Mixed-precision quantization & warm CPU session scope:** Naive full `A8W8` quantization collapses ranking (`Spearman rho = -0.02133`) because 8-bit activation quantization noise swamps subtle `1 - cos(anchor, recon)` feature discrepancies. Keeping MobileNetV2 encoders in FP32 while statically quantizing the 9 dense FPN + Grad-CAM head convolutions (`champion_mixed_int8.onnx`) preserves **0.99983 Spearman parity** (`0.00200` score MAE, `0.00106` heatmap MAE, `59/60 = 98.33%` gate agreement) on the 60-image diagnostic parity set (current local static INT8 calibration reused `15` normal test images; future exports enforce a dedicated `train/good` split). Warm ONNX `session.run()` took **17.73 ms p95** (`15` warmup + `80` timed calls on 4 threads, i5-9300H, excluding image decode, overlay rendering, and HTTP); end-to-end line timing against the `25 ms` cycle budget remains untested.

<p>
  <img src="reports/figures/ablation_quality_pareto.png" width="49%" alt="Full-Test Macro Image AUROC vs Warm Intel i5-9300H CPU p95 Latency" />
  <img src="reports/figures/aoi_cost_triage_savings.png" width="49%" alt="FP32 Holdout 10k-Unit AOI Cost vs Defect Capture Rate Across Triage Policies" />
</p>

### 3-Zone AOI Cost Triage Holdout Evaluation (`n = 1,208` FP32 Stratified Holdout)

Calibrating dual gates `(tau_low, tau_high)` on KD Student FP32 scores (`30%` split, `n = 517`, `0.90x` safety factor on `<= 10%` QA capacity) and evaluating on the remaining `1,208` FP32 holdout parts (`881/1,208 = 72.9%` test defect prevalence, assuming `$120` escape, `$8` scrap, `$2.50` QA with 100% QA accuracy, scaled per `10,000` parts) yields `343` false escapes, `30` false scraps, and `104` QA reviews:

| Inspection Policy | Gates (`tau_low / tau_high`) | QA Review Rate | False Scrap Rate | Defect Capture | Batch Cost / 10k Parts | Savings vs Fixed `0.50` |
|---|---|---:|---:|---:|---:|---:|
| **No Inspection (Ship All)** | `None` | `0.00%` | `0.00%` | `0.00%` | `$875,166` | `-$228,477` |
| **Fixed Threshold (`p >= 0.50`)** | `0.5000 / 0.5000` | `0.00%` | `0.00%` | `26.11%` | `$646,689` | `$0` |
| **Cost-Optimal 2-Zone** | `0.0202 / 0.0202` | `0.00%` | `9.17%` | `54.48%` | `$400,331` | `+$246,358` |
| **Champion 3-Zone AOI Triage** | **`0.0140 / 0.0202`** | **`8.61%`** | **`9.17%`** | **`61.07%`** | **`$344,868`** | **`+$301,821 (-46.67%)`** |

---

## System Architecture

```mermaid
flowchart LR
    A["Colab T4 GPU: MVTec AD train/good + Synthetic Defects"] --> B["WideResNet-50-2 Teacher to MobileNetV2 KD Student"]
    B --> C["Local Mixed-Precision Static INT8 Head-Only QDQ 3.49 MB"]
    C --> D["DuckDB + Pandera Audit & 3-Zone AOI Triage Optimizer"]
    D --> E["Shared Pure-NumPy Preprocess & CPU ONNX FastAPI /inspect"]
    E --> F["4-Tab Streamlit 1.68 Workbench via 4.48 MB Cloud Bundle"]
```

A single YAML configuration ([`configs/config.yaml`](configs/config.yaml)) and single-source metrics artifact ([`reports/metrics_summary.json`](reports/metrics_summary.json)) drive Colab bundle ingestion, DuckDB + Pandera validation, CPU profiling, 3-zone AOI optimization, FastAPI serving (`/health`, `/model-info`, `/inspect`, `/inspect/batch`, `/metrics`), and the 4-tab Streamlit workbench backed by a **4.48 MB** bundle in `app/data/` with zero `torch` runtime dependency.

---

## Key Engineering Decisions

### 1. MVTec AD FP32 Training Hygiene, Multi-Scale KD & Pandera Governance

All FP32 model weights (`Teacher`, `Student No-KD`, `Student KD FP32`) strictly consume the `3,629` defect-free `train/good` images paired with procedural Perlin-blob, CutPaste-scar, stain, and blur-spot synthesis inside [`notebooks/colab_t4_train_distill_export.ipynb`](notebooks/colab_t4_train_distill_export.ipynb). DuckDB and two Pandera schemas ([`src/data/validate.py`](src/data/validate.py)) verify **0 train/test path overlap**, **0 nulls** across all `1,725` unseen test predictions, and exact `64x64` mask alignment across all `60` curated samples. Multi-scale cosine discrepancy + soft-logit + heatmap + Grad-CAM distillation lifts MobileNetV2 Macro Image AUROC by **+2.32 pts** over No-KD (`80.26% -> 82.58%`) and Overall Image AP to **90.21%**, achieving `97.9%` to `100.0%` AUROC on texture lines (`leather`, `carpet`, `wood`, `tile`). (Note: the current local `A16W8` and `Mixed INT8` artifacts reused `15` normal test images for static calibration; [`src/data/ingest_colab.py`](src/data/ingest_colab.py) now enforces disjoint `train/good` ID and SHA-256 checks for future exports.)

<p>
  <img src="reports/figures/mvtec_category_auroc_profile.png" width="100%" alt="Per-Category Image AUROC and Pixel Localization Gains Across 15 MVTec AD Lines" />
</p>

### 2. Sensitivity-Guided Mixed-Precision INT8 Root-Cause Fix

Static full `A8W8` quantization (`student_mnv2_kd_naive_int8.onnx`, `1.38 MB`) collapsed `Spearman rho` from `1.000` to **`-0.02133`** (`prob MAE = 0.35540`) because 8-bit activation rounding noise overwhelms the delicate cosine feature discrepancy between frozen and reconstructed MobileNetV2 channels. Raising activations to `QUInt16` (`student_mnv2_kd_a16w8.onnx`, `1.42 MB`) restored `100%` of 60-sample AUROC (`73.63%`, `rho = 0.96154`), proving activation quantization noise as the exact cause, at `79.36 ms p95`. Selectively quantizing only the `9` dense FPN + Grad-CAM head convolutions (`champion_mixed_int8.onnx` in [`src/data/ingest_colab.py`](src/data/ingest_colab.py)) preserves **`0.99983` Spearman parity** (`0.00200` probability MAE, `0.00106` anomaly-map MAE) while cutting model size **31.3x** (`109.13 MB -> 3.49 MB`).

<p>
  <img src="reports/figures/quantization_sensitivity_audit.png" width="100%" alt="Naive Full A8W8 Collapse vs A16W8 Root-Cause Proof and Champion Mixed-Precision Recovery" />
</p>

### 3. Edge CPU SLA Profiling, Algebraic Grad-CAM & Zero-Skew Serving

Both offline preprocessing and online FastAPI / Streamlit serving share [`src/features/preprocess.py`](src/features/preprocess.py) and [`src/inference/engine.py`](src/inference/engine.py) (`0.00e+00` PIL-vs-bytes tensor skew). Exporting exact algebraic `ReLU(sum_c w_c * A_c)` Grad-CAM directly inside the ONNX graph eliminates backward passes and removes PyTorch completely from production serving. Profiling on an Intel Core i5-9300H (`4` cores / `8` threads, `8 GB` RAM) via [`src/benchmarks/latency_profiler.py`](src/benchmarks/latency_profiler.py) achieves **15.65 ms p50** and **17.73 ms p95** (`66.88 FPS`, **6.68x** Teacher p95 speedup), with `batch=1` streaming outperforming larger batches (`77.19 FPS` vs `43.58 FPS` at `batch=16`) due to CPU cache locality.

<p>
  <img src="reports/figures/edge_cpu_latency_scaling.png" width="100%" alt="Intel Core i5-9300H CPU Latency Percentiles and Batch Throughput Scaling" />
</p>

### 4. Camera Perturbation Stress Testing & Vision Telemetry PSI Monitoring

Because production inspection cameras suffer exposure drift, focus blur, JPEG artifacts, and sensor noise, [`src/monitoring/drift_audit.py`](src/monitoring/drift_audit.py) computes 10-bin Population Stability Index (PSI) across luminance, contrast, and edge density alongside live stress testing across all `60` curated holdout samples. Comparing `test/good` (`467`) against `train/good` (`3,629`) surfaces `2/4` category-mix PSI alerts (`max PSI = 0.38085` on `luminance_mean`). Under synthetic camera perturbations (`sev = 0.75`), exposure shifts remain resilient (`78.67%` AUROC, `0.0864` heatmap MAE), whereas high-frequency sensor noise (`49.19%` AUROC, `edge PSI = 7.9150`) and heavy JPEG compression (`53.48%` AUROC) trigger immediate telemetry alerts before corrupted frames reach automated scrap gates.

<p>
  <img src="reports/figures/camera_drift_and_gradcam_grid.png" width="100%" alt="Camera Perturbation Stress Degradation Curves and Live Champion INT8 Grad-CAM Localization" />
</p>

---

## Project Structure

```text
industrial-defect-onnx-inspector/
├── .github/workflows/ci.yml                  # Ruff + Pytest CI pipeline
├── .streamlit/config.toml                    # GitHub Light & Dark dual theme
├── app/
│   ├── data/                                 # Lean serving bundle (4.48 MB: Champion INT8 ONNX + 60 samples + parquets)
│   └── dashboard.py                          # 4-tab Streamlit 1.68 dual-theme workbench
├── configs/config.yaml                       # 15 MVTec AD categories, ONNX contract, AOI costs & SLA config
├── docs/
│   └── Industrial_Defect_ONNX_Inspector_Case_Study.pdf  # 9-slide CanonicalDeck case study
├── notebooks/
│   └── colab_t4_train_distill_export.ipynb   # Google Colab T4 training, KD, and ONNX export notebook
├── reports/
│   ├── figures/                              # 6 static analytical charts (240 DPI)
│   ├── data_quality_audit.json               # DuckDB & Pandera audit summary
│   └── metrics_summary.json                  # Single source of truth for all metrics
├── src/
│   ├── api/main.py                           # FastAPI /health, /model-info, /inspect, /inspect/batch, /metrics
│   ├── benchmarks/latency_profiler.py        # CPU p50/p95/p99, batch/thread scaling & quantization parity profiler
│   ├── data/{ingest_colab.py,validate.py}    # Colab bundle extractor, mixed-precision INT8 builder & Pandera audit
│   ├── features/preprocess.py                # Shared ImageNet preprocess, telemetry, perturbations & overlays
│   ├── inference/engine.py                   # Pure ONNX Runtime CPU inspector (zero PyTorch)
│   ├── models/cost_triage.py                 # 3-zone AOI cost optimizer & holdout policy evaluator
│   ├── monitoring/drift_audit.py             # Vision PSI & camera perturbation stress harness
│   ├── reporting/build_figures.py            # 240-DPI Matplotlib figure generator
│   └── utils/config.py                       # YAML config & atomic JSON utilities
├── tests/                                    # 34 automated tests (contracts, parity, triage, API, AppTest, hygiene)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt                          # Decoupled Streamlit Community Cloud runtime
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional).

```bash
# 1. Install dependencies and run lint + all 34 automated tests
uv sync --all-groups
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI and Streamlit in separate terminals (http://localhost:8000/docs and http://localhost:8501)
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
uv run streamlit run app/dashboard.py

# 3. Or run both services via Docker Compose
docker compose up --build

# 4. Reproduce local mixed-precision INT8, CPU benchmarks, AOI triage, drift & figures from Colab bundle
make ingest-colab && make validate && make benchmark && make triage && make drift && make figures
```

---

## License & Author

- Source code is licensed under the [MIT License](LICENSE).
- Dataset attribution: **MVTec Anomaly Detection (MVTec AD)** dataset (`5,354` high-resolution images across `15` industrial object and texture categories with pixel ground-truth masks) by Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger ([mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad), CVPR 2019 / IJCV 2021), distributed under **CC BY-NC-SA 4.0** for non-commercial research and educational evaluation.
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
