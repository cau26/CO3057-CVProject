<div align="center">

🌐 **English** | [Tiếng Việt](README.vi.md)

# Size-Aware Local Virtual Try-On with True-Scale Calibration

**Hệ thống Thử đồ Ảo Cục bộ Nhận thức Kích cỡ với Hiệu chuẩn Tỉ lệ Thật**

*Computer Vision Course Project (CO3057) — Faculty of Computer Science and Engineering*
*Ho Chi Minh City University of Technology (HCMUT) — VNU-HCM*

[![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU_Only-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8n](https://img.shields.io/badge/YOLOv8n-Pose_%2B_Seg-00B4D8?style=flat-square)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/Pytest-35%2F35_Passed-brightgreen?style=flat-square)](tests/)
[![Report EN](https://img.shields.io/badge/Report_(EN)-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](report/report_en.pdf)
[![Report VI](https://img.shields.io/badge/Report_(VI)-PDF-D9534F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](report/report.pdf)
[![AI Usage](https://img.shields.io/badge/AI_Usage-Disclosed-6f42c1?style=flat-square)](AI_USAGE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Overview

Most deep-learning virtual try-on (VTON) systems automatically stretch any garment onto a wearer's silhouette (**auto-stretch**), hiding physical fit defects while requiring cloud GPU uploads of full-body photographs.

This project implements a **100% offline, CPU-only static-image prototype** demonstrating the technical feasibility of **size-aware virtual try-on with true-scale calibration**:

1. **Multi-Mode True-Scale Calibration (`atm_card` | `height` | `hybrid`):** Recovers centimeter-per-pixel scale $s$ via subject-first Wrist-ROI CIE Lab Canny detection of an ISO/IEC 7810 ID-1 reference card ($8.56 \times 5.398\text{ cm}$), manual height input, or a $60/40$ hybrid fusion with an automatic $[120, 220]\text{ cm}$ implied-height safety gate (`height_fallback`) and cross-view propagation across `Front`, `Side`, and `Back`.
2. **Multi-View Body Measurement & Anti-Tightness Fit Scoring:** Combines `YOLOv8n-pose`, `YOLOv8n-seg` (benchmarked against classical `GrabCut`), pose-guided arm subtraction, and Ramanujan's ellipse circumference approximation to estimate 7 physical dimensions ($H, W_{\text{front}}, W_{\text{back}}, V_1, V_2, V_3, L_{\text{torso}}$) and score sizes `XS–XL` with a four-component confidence index.
3. **True-Scale Geometric Warping & Classical Blending:** Maps flat-lay garment measurements ($W_{\text{garment}}, L_{\text{garment}}$) directly into target pixels $W_{\text{px}} = W_{\text{garment}} / s$ using 14-vertex **Delaunay piecewise affine** warping (benchmarked against `Affine` and `Homography`) and **Alpha Feathering** (benchmarked against `Direct`, `Laplacian Pyramid`, `Poisson Clone`, and `Reinhard Lab` color transfer).
4. **Privacy-by-Design Execution:** Processes raw photos in memory with zero cloud transmission, automatically blurs faces and card interiors on all exported figures, and excludes private inputs (`data/user_private/`) via `.gitignore`.

---

## System Architecture

```mermaid
flowchart LR
    A["3-View User Photos\n(Front, Side, Back)"] --> B["Preprocess & Pose\n(YOLOv8n-pose)"]
    B --> C["Silhouette\n(YOLOv8n-seg / GrabCut)"]
    B --> D["Wrist-ROI Calibration\n(ID-1 Card / Height / Hybrid)"]
    C --> E["Arm Subtraction &\nRamanujan V1, V2, V3"]
    D --> E
    F["Flat-Lay Garment +\nSize Chart (XS-XL)"] --> G["Garment Seg &\n11 Structural Anchors"]
    E --> H["FitEngine\n(Anti-Tightness + Conf)"]
    G --> H
    H --> I["True-Scale Warp\n(Affine / Homog / Delaunay)"]
    I --> J["Blending & Anonymize\n(Feather / Pyr / Poisson)"]
```

### Visual Highlights (Anonymized Real Indoor Captures)

<p align="center">
  <img src="report/graphics/exp_autostretch_vs_truescale_grid.png" width="94%" alt="Auto-Stretch vs True-Scale S/M/XL Grid with Real Reference"/>
  <br/>
  <em><strong>Fit Transparency (Experiment 3a):</strong> Top row (<code>Auto-Stretch / Affine</code>) collapses S, M, and XL into the same 208.1 × 299.6 px frame. Bottom row (<code>True-Scale / Delaunay</code>) grows monotonically from S (269.1 × 311.3 px) to XL (337.6 × 379.8 px), matching the physical M and XL reference captures on the right.</em>
</p>

<p align="center">
  <img src="report/graphics/exp_multiview_diagnostics_toi.png" width="94%" alt="Three-view body measurement diagnostics"/>
  <br/>
  <em><strong>Three-View Diagnostics:</strong> 17-keypoint COCO pose, refined silhouette contour, Wrist-ROI ID-1 card frame, and chest/waist/hip scanlines (faces and card digits automatically blurred).</em>
</p>

---

## Controlled Evaluation (5 Experiments)

All results below were executed locally on a **Windows 11 CPU-only laptop** (Intel x86-64, 20 logical threads, no GPU) via `python scripts/run_experiments.py` on **9 indoor three-view capture sets** (27 real photos across 2 male subjects with tailor's-tape ground truth) and **2 physical flat-lay shirts**.

### 1. Calibration Accuracy & Stress Tests (Experiment 1)

| Subject / Case | Mode (`Effective`) | Height Est. (cm) | MAE (cm) $\downarrow$ | Rel. Error $\downarrow$ | Rec. Size / Conf |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Subject 1 (`170 cm`) | `atm_card` | 177.31 | 6.21 | 8.89% | M / 87.3% |
| Subject 1 (`170 cm`) | `height` | 170.00 | **3.97** | **7.07%** | S / 86.2% |
| Subject 1 (`170 cm`) | `hybrid` | 174.39 | 5.24 | 8.03% | M / **93.0%** |
| Subject 2 (`178 cm`) | `atm_card` | 170.80 | 5.51 | 7.48% | S / 90.3% |
| Subject 2 (`178 cm`) | `height` | 178.00 | **4.90** | **7.12%** | S / 87.3% |
| Subject 2 (`178 cm`) | `hybrid` | 173.68 | 5.25 | 7.29% | S / **91.1%** |
| 3 Stress Cases (occluded / non-std / no card) | `hybrid` $\rightarrow$ `height_fallback` | 178.00 | 8.69–10.69 | 11.5–14.0% | Safe fallback (0 crashes) |

### 2. Silhouette, Clothing Sensitivity, Blending & CPU Runtime (Experiments 2–5)

| Experiment | Key Comparison | Measured Result |
| :--- | :--- | :--- |
| **Exp 2a — Silhouette Backend** | `YOLOv8n-seg` vs. `GrabCut` (3 views) | `YOLOv8n-seg`: **230–252 ms** (85–88× faster); `GrabCut`: **19.6–22.1 s**, Front IoU drops to **0.699** on Subject 2 (MAE rises 4.90 $\rightarrow$ 8.16 cm, misrecommends XL) |
| **Exp 2b — Attire Looseness** | `Base` vs. `Fitted` vs. `Baggy` | Loose `Baggy` shirts inflate waist $V_2$ by **+36.04 to +38.39 cm** (MAE doubles to 11.9–13.1 cm), confirming fitted capture attire is required |
| **Exp 3 — Fit & Warping** | `Affine` (3 pts) vs. `Homography` (4 pts) vs. `Delaunay` (14 pts) | All reach **0.00 px** anchor interpolation error; `Delaunay` runs in **41.9–53.3 ms** with independent shoulder/chest/waist/hem control |
| **Exp 4 — Blending & Color** | 6 methods (`Direct`, `Feather`, `Pyramid`, `Poisson` $\pm$ `Reinhard`) | `Poisson` & `Pyramid` cut `Seam Energy` by **79%–84%** (280 $\rightarrow$ 46–60) but introduce skin bleed / halos; **`Feathering`** (`164.6 ms`) best preserves garment dye |
| **Exp 5 — CPU Latency** | Warm 3-run average (`1280 px`, CPU) | 3-view onboarding: **1.82 s**; Single-view front try-on (`Feathering`): **296.6 ms (3.37 FPS)**; Interactive S/M/XL switch: **205.7 ms (4.86 FPS)** |

> **Scope & Limitations Note:** This repository demonstrates small-scale technical feasibility on 2 male subjects and 2 T-shirts. Real female-subject validation (female size profile is verified via synthetic unit tests), loose-clothing detection, 3D fabric fold simulation, and real-time INT8/ONNX webcam throughput ($\ge 15\text{ FPS}$) remain open for future work. See Chapter 6 of the report for a full candid analysis.

---

## Repository Structure

```text
CO3057-CVProject/
├── src/                        # 12 modular pipeline files
│   ├── schemas.py              # Unified dataclasses & data contracts
│   ├── preprocessing.py        # In-memory EXIF-safe loader & anti-aliased resize
│   ├── pose_module.py          # YOLOv8n-pose wrapper & multi-person selection
│   ├── silhouette_module.py    # YOLOv8n-seg & GrabCut backends + morphology
│   ├── calibration_module.py   # Wrist-ROI Lab Canny ID-1 detector & 3-mode scale
│   ├── measurement_module.py   # Pose-guided arm subtraction & Ramanujan V1/V2/V3
│   ├── segmentation_module.py  # Flat-lay garment segmentation & 11 anchors
│   ├── fit_engine.py           # Anti-tightness size scorer & 4-part confidence
│   ├── warping_module.py       # Affine, Homography & 14-pt Delaunay warpers
│   ├── blending_module.py      # Direct, Feather, Pyramid, Poisson, Reinhard + Seam Energy
│   ├── eval_module.py          # GT error computation & automatic face/card blur
│   └── pipeline.py             # End-to-end 9-stage orchestrator
├── configs/
│   ├── default.yaml            # Centralized thresholds, scanlines & privacy flags
│   └── size_charts.json        # Physical measured real chart + male/female XS-XL charts
├── scripts/
│   ├── run_tryon.py            # Single-case interactive try-on CLI
│   └── run_experiments.py      # Reproducible 5-experiment evaluation & figure generator
├── tests/
│   ├── synthetic_factory.py    # Known-scale synthetic 3-view subject & garment generator
│   ├── test_pipeline_phase1.py # 7 Phase 1 unit & end-to-end tests
│   └── test_pipeline_phase2.py # 28 Phase 2 warping, blending & integration tests
├── data/garments/              # 2 real flat-lay T-shirt samples (M blue, XL navy)
├── report/
│   ├── report_en.tex / .pdf    # Academic English Final Report (56 pages)
│   ├── report.tex / .pdf       # Vietnamese Final Report (56 pages)
│   ├── chapters_en/            # Modular English LaTeX chapters & appendices
│   ├── chapters/               # Modular Vietnamese LaTeX chapters & appendices
│   └── graphics/               # 9 anonymized 220 DPI evaluation figures
├── AI_USAGE.md                 # Transparent AI usage disclosure (EN)
├── AI_USAGE.vi.md              # Transparent AI usage disclosure (VI)
├── requirements.txt            # Pinned CPU-only Python dependencies
└── LICENSE                     # MIT License
```

---

## Quick Start

### 1. Installation (Windows PowerShell, CPU-Only)

```powershell
git clone https://github.com/cau26/CO3057-CVProject.git
cd CO3057-CVProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Offline Verification Without Private Photos (35/35 Tests)

```powershell
python -m pytest -v
```

### 3. Single-Case Virtual Try-On CLI

Place your own three-view photos (`front.jpg`, `side.jpg`, `back.jpg`) in a local folder (kept git-ignored under `data/user_private/`):

```powershell
python scripts/run_tryon.py `
  --front data/user_private/sample/front.jpg `
  --side data/user_private/sample/side.jpg `
  --back data/user_private/sample/back.jpg `
  --garment data/garments/shirt_M_blue.jpg `
  --garment-id tshirt_measured_real --size M --height-cm 170 `
  --calib-mode hybrid --warp-method delaunay --blend-method feathering `
  --compare-baseline --save-output outputs/demo_run
```

### 4. Reproduce All 5 Controlled Experiments

```powershell
python scripts/run_experiments.py
```

---

## Documentation & Academic Integrity

- **Final Report (English — CLC Submission):** [`report/report_en.pdf`](report/report_en.pdf) ([LaTeX Source](report/report_en.tex))
- **Final Report (Vietnamese):** [`report/report.pdf`](report/report.pdf) ([LaTeX Source](report/report.tex))
- **AI Usage Disclosure:** [`AI_USAGE.md`](AI_USAGE.md) | [`AI_USAGE.vi.md`](AI_USAGE.vi.md) — Transparent breakdown of AI coding assistance vs. the author's system design, 100% real data collection, and verification.

---

## Author & Advisor

- **Student:** Nguyễn Hữu Cầu — Student ID `2352129` (HCMUT)
- **Advisor:** Dr. Nguyễn Đức Dũng — Faculty of Computer Science and Engineering, HCMUT

## License

This project is released under the [MIT License](LICENSE).
