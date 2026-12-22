<div align="center">

🌐 **English** | [Tiếng Việt](AI_USAGE.vi.md)

# AI Usage Disclosure

</div>

This document transparently discloses the scope, purpose, and verification procedures for artificial intelligence tools used to assist during this individual **Computer Vision (CO3057)** course project at Ho Chi Minh City University of Technology (HCMUT – VNU-HCM).

- **Project:** Size-Aware Local Virtual Try-On with True-Scale Calibration
- **Author:** Nguyễn Hữu Cầu (Student ID: `2352129`)
- **Advisor:** Dr. Nguyễn Đức Dũng
- **Repository:** `https://github.com/cau26/CO3057-CVProject`

## 1. AI Tools Used

- **Local AI Coding Assistant (Antigravity / Gemini):** Used to summarize course lecture slides, assist in software architecture design according to specifications described by the author, draft unit tests, debug image-processing geometry, and assist with LaTeX formatting.
- **Image Generation Model (stored outside the repository):** Used solely to generate 3 pose-reference illustrations and 2 tape-measurement diagrams to standardize real self-capture; none of those illustrations were included in the evaluation dataset or experimental metrics.

## 2. Division of Responsibilities and Usage Scope

| Work Area | AI Tool Assistance | Author's Decisions and Verification |
| :--- | :--- | :--- |
| **Course Knowledge Synthesis** | Summarized techniques from 12 CO3057 lecture slide decks into a reference knowledge map | Supplied course materials, selected techniques fitting the project scope, and verified formulas |
| **Project Direction & System Design** | Assisted in software architecture design, data contracts, and mathematical formalization based on requirements specified by the author | Defined all core ideas, requirements, and design direction: 3-view input (`Front`, `Side`, `Back`), multi-mode calibration (`atm_card`, `height`, `hybrid`), anti-tightness fit priority, 100% local CPU execution, and subject-first detection |
| **Real Data Collection & Ground Truth** | **Not involved (0% AI-generated experimental data)** | Captured all 27 real indoor 3-view photographs across 9 cases on 2 subjects, photographed 2 physical flat-lay shirts, and measured all 7 body dimensions and 3 garment sizes (`S`, `M`, `XL`) by tailor's tape |
| **Code Implementation & Testing** | Assisted in writing Python modules in `src/`, two CLIs in `scripts/`, and 35 automated tests in `tests/` | Installed the environment, ran all tests and experiments locally, and inspected visual outputs directly to guide fixes for room-clutter false positives, finger-occluded cards, arm-torso overlap, and Poisson color bleed |
| **LaTeX Report & Documentation** | Assisted in building the LaTeX skeleton from the template provided by the author, checking cross-references, drafting prose to style guidelines, and checking formatting | Set strict top-down non-overclaiming style standards, reviewed every chapter line by line, rejected off-domain experiments, and finalized all content |

## 3. Verification and Academic Integrity

- **Zero fabricated metrics:** Every MAE, IoU, `Seam Energy`, pixel dimension, and CPU latency figure reported in this repository and report is extracted directly from real execution logs (`outputs/phase2_experiments/summary_all.json`) and the passing `pytest` suite (`35/35 pass`) on the author's local machine.
- **Zero fabricated citations:** Every cited work (Szeliski, OpenCV, Canny, Burt & Adelson, Reinhard, Pérez, Rother, Ramanujan, ISO/IEC 7810, YOLOv8, CP-VTON, VITON-HD, HR-VITON, IDM-VTON) is verified, and external benchmark figures in Chapter 2 are explicitly attributed to their original papers.
- **Privacy protection:** Personal photographs in `data/user_private/` are excluded from public Git via `.gitignore`, and all 9 figures in `report/graphics/` have faces and bank card interiors automatically blurred.

## 4. Author Declaration

The author directly reviewed, executed, verified, and understands the mechanics of all source code, mathematical formulations, and experimental outputs, and assumes full academic responsibility for both the repository and the final report.
