<div align="center">

🌐 [English](README.md) | **Tiếng Việt**

# Size-Aware Local Virtual Try-On with True-Scale Calibration

**Hệ thống Thử đồ Ảo Cục bộ Nhận thức Kích cỡ với Hiệu chuẩn Tỉ lệ Thật**

*Đồ án môn Thị giác Máy tính (CO3057) — Khoa Khoa học và Kỹ thuật Máy tính*
*Trường Đại học Bách khoa (HCMUT) — ĐHQG TP.HCM*

[![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU_Only-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8n](https://img.shields.io/badge/YOLOv8n-Pose_%2B_Seg-00B4D8?style=flat-square)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/Pytest-35%2F35_Passed-brightgreen?style=flat-square)](tests/)
[![Report EN](https://img.shields.io/badge/Report_(EN)-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](report/report_en.pdf)
[![Report VI](https://img.shields.io/badge/Report_(VI)-PDF-D9534F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](report/report.pdf)
[![AI Usage](https://img.shields.io/badge/AI_Usage-Disclosed-6f42c1?style=flat-square)](AI_USAGE.vi.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Tổng quan

Phần lớn hệ thống thử đồ ảo dựa trên học sâu hiện nay tự động kéo giãn mọi cỡ áo cho khớp vừa với thân người (**auto-stretch**), làm che khuất tình trạng chật hay rộng thực tế đồng thời buộc người dùng tải ảnh toàn thân lên máy chủ đám mây.

Đồ án này xây dựng một **nguyên mẫu thử áo trên ảnh tĩnh chạy 100% cục bộ trên CPU** nhằm chứng minh tính khả thi kỹ thuật của hướng **thử đồ ảo nhận thức kích cỡ theo tỉ lệ thật**:

1. **Hiệu chuẩn tỉ lệ thật 3 chế độ (`atm_card` | `height` | `hybrid`):** Khôi phục tỉ lệ $s$ (cm/px) bằng chiến lược dò thẻ ISO/IEC 7810 ID-1 ($8.56 \times 5.398\text{ cm}$) quanh vùng cổ tay theo không gian màu CIE Lab kết hợp Canny, nhập chiều cao thủ công, hoặc hợp nhất $60/40$ có cổng bảo vệ chiều cao $[120, 220]\text{ cm}$ (`height_fallback`) và truyền tỉ lệ sang cả ba góc nhìn `Front`, `Side`, `Back`.
2. **Đo cơ thể đa góc nhìn & Chấm điểm độ vừa ưu tiên tránh chật:** Kết hợp `YOLOv8n-pose`, `YOLOv8n-seg` (đối chứng với `GrabCut`), trừ cánh tay dẫn hướng khung xương và xấp xỉ chu vi elip Ramanujan để ước lượng 7 chỉ số cơ thể ($H, W_{\text{front}}, W_{\text{back}}, V_1, V_2, V_3, L_{\text{torso}}$), từ đó chấm điểm cỡ `XS–XL` kèm chỉ số độ tin cậy 4 thành phần.
3. **Biến dạng tỉ lệ thật & Hòa trộn cổ điển:** Ánh xạ trực tiếp số đo thật của áo ($W_{\text{garment}}, L_{\text{garment}}$) sang kích thước pixel đích $W_{\text{px}} = W_{\text{garment}} / s$ bằng lưới tam giác **Delaunay 14 điểm** (đối chứng với `Affine` và `Homography`) cùng phương pháp hòa trộn **Alpha Feathering** (đối chứng với `Direct`, `Laplacian Pyramid`, `Poisson Clone` và chuyển màu `Reinhard Lab`).
4. **Bảo vệ quyền riêng tư ngay từ thiết kế:** Nạp xử lý ảnh trong RAM không gửi dữ liệu ra mạng, tự động làm mờ khuôn mặt cùng nội dung thẻ ngân hàng trên mọi ảnh xuất ra, và loại trừ ảnh riêng tư (`data/user_private/`) qua `.gitignore`.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    A["Ảnh 3 góc nhìn\n(Front, Side, Back)"] --> B["Tiền xử lý & Tư thế\n(YOLOv8n-pose)"]
    B --> C["Tách hình bóng\n(YOLOv8n-seg / GrabCut)"]
    B --> D["Hiệu chuẩn Wrist-ROI\n(Thẻ ID-1 / Height / Hybrid)"]
    C --> E["Trừ cánh tay &\nElip Ramanujan V1, V2, V3"]
    D --> E
    F["Ảnh áo trải phẳng +\nBảng cỡ (XS-XL)"] --> G["Tách nền áo &\n11 điểm mốc cấu trúc"]
    E --> H["FitEngine\n(Tránh chật + Độ tin cậy)"]
    G --> H
    H --> I["Biến dạng True-Scale\n(Affine / Homog / Delaunay)"]
    I --> J["Hòa trộn & Ẩn danh\n(Feather / Pyr / Poisson)"]
```

### Minh họa kết quả (Ảnh thực tế đã ẩn danh)

<p align="center">
  <img src="report/graphics/exp_autostretch_vs_truescale_grid.png" width="94%" alt="Lưới đối chứng Auto-Stretch và True-Scale"/>
  <br/>
  <em><strong>Tính minh bạch kích cỡ (Thực nghiệm 3a):</strong> Hàng trên (<code>Auto-Stretch / Affine</code>) ép cả 3 cỡ S, M, XL vào cùng khung 208.1 × 299.6 px. Hàng dưới (<code>True-Scale / Delaunay</code>) tăng đơn điệu từ S (269.1 × 311.3 px) đến XL (337.6 × 379.8 px), tương ứng rõ rệt với hai ảnh mặc thật đối chứng cỡ M và XL bên phải.</em>
</p>

<p align="center">
  <img src="report/graphics/exp_multiview_diagnostics_toi.png" width="94%" alt="Chẩn đoán đo cơ thể 3 góc nhìn"/>
  <br/>
  <em><strong>Chẩn đoán 3 góc nhìn:</strong> Khung xương 17 khớp COCO, đường bao hình bóng, khung thẻ ID-1 vùng cổ tay và các đường quét đo ngực, eo, hông (khuôn mặt và chữ số trên thẻ được làm mờ tự động).</em>
</p>

---

## Tóm tắt 5 Thực nghiệm Đối chứng

Toàn bộ kết quả chạy ngoại tuyến trên máy tính cá nhân **Windows 11 chỉ dùng CPU** (Intel x86-64, 20 luồng logic, không GPU) bằng lệnh `python scripts/run_experiments.py` trên **9 bộ ảnh ba góc nhìn thực tế trong phòng ở** (27 ảnh của 2 chủ thể nam có số đo thước dây) và **2 mẫu áo trải phẳng thật**.

### 1. Độ chính xác hiệu chuẩn & Ca khắc nghiệt (Thực nghiệm 1)

| Chủ thể / Trường hợp | Chế độ (`Thực dùng`) | Chiều cao (cm) | MAE (cm) $\downarrow$ | Lỗi % $\downarrow$ | Gợi ý / Độ tin cậy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Chủ thể 1 (`170 cm`) | `atm_card` | 177.31 | 6.21 | 8.89% | M / 87.3% |
| Chủ thể 1 (`170 cm`) | `height` | 170.00 | **3.97** | **7.07%** | S / 86.2% |
| Chủ thể 1 (`170 cm`) | `hybrid` | 174.39 | 5.24 | 8.03% | M / **93.0%** |
| Chủ thể 2 (`178 cm`) | `atm_card` | 170.80 | 5.51 | 7.48% | S / 90.3% |
| Chủ thể 2 (`178 cm`) | `height` | 178.00 | **4.90** | **7.12%** | S / 87.3% |
| Chủ thể 2 (`178 cm`) | `hybrid` | 173.68 | 5.25 | 7.29% | S / **91.1%** |
| 3 ca khắc nghiệt (che thẻ / lệch tư thế / không thẻ) | `hybrid` $\rightarrow$ `height_fallback` | 178.00 | 8.69–10.69 | 11.5–14.0% | Hạ cấp an toàn (0 sập) |

### 2. Hình bóng, Độ nhạy trang phục, Hòa trộn & Hiệu năng CPU (Thực nghiệm 2–5)

| Thực nghiệm | Nội dung đối chứng | Kết quả đo được |
| :--- | :--- | :--- |
| **TN 2a — Tách hình bóng** | `YOLOv8n-seg` so với `GrabCut` (3 góc) | `YOLOv8n-seg`: **230–252 ms** (nhanh hơn 85–88 lần); `GrabCut`: **19.6–22.1 s**, Front IoU giảm xuống **0.699** trên Chủ thể 2 (MAE tăng 4.90 $\rightarrow$ 8.16 cm, gợi ý sai sang XL) |
| **TN 2b — Độ rộng trang phục** | `Base` so với `Fitted` và `Baggy` | Áo `Baggy` làm phồng vòng eo $V_2$ thêm **+36.04 đến +38.39 cm** (MAE tăng hơn gấp đôi lên 11.9–13.1 cm), khẳng định yêu cầu mặc đồ gọn khi chụp |
| **TN 3 — Độ vừa & Biến dạng** | `Affine` (3 điểm), `Homography` (4 điểm), `Delaunay` (14 điểm) | Cả 3 đạt **0.00 px** sai số kiểm tra nội suy điểm neo; `Delaunay` mất **41.9–53.3 ms**, kiểm soát cục bộ riêng vai, ngực, eo, gấu |
| **TN 4 — Hòa trộn & Màu sắc** | 6 cấu hình (`Direct`, `Feather`, `Pyramid`, `Poisson` $\pm$ `Reinhard`) | `Poisson` và `Pyramid` giảm `Seam Energy` **79%–84%** (280 $\rightarrow$ 46–60) nhưng gây lem màu da / quầng biên; **`Feathering`** (`164.6 ms`) giữ màu vải thật tốt nhất |
| **TN 5 — Hiệu năng CPU** | Trung bình 3 lượt ấm (`1280 px`, CPU) | Khởi tạo 3 góc: **1.82 s**; Thử áo 1 góc chính diện (`Feathering`): **296.6 ms (3.37 FPS)**; Đổi cỡ S/M/XL: **205.7 ms (4.86 FPS)** |

> **Lưu ý về phạm vi & hạn chế:** Đồ án mới chứng minh tính khả thi kỹ thuật trên quy mô nhỏ (2 chủ thể nam và 2 mẫu áo phông). Việc kiểm chứng hồ sơ nữ trên người thật (hiện mới kiểm thử trên dữ liệu tổng hợp), tự phát hiện quần áo rộng, mô phỏng nếp nhăn 3D và tối ưu webcam thời gian thực INT8/ONNX ($\ge 15\text{ FPS}$) được trình bày rõ ở Chương 6 hướng phát triển tương lai.

---

## Cấu trúc kho mã nguồn

```text
CO3057-CVProject/
├── src/                        # 12 tệp mô-đun lõi của hệ thống
│   ├── schemas.py              # Cấu trúc dữ liệu và hợp đồng truyền tin
│   ├── preprocessing.py        # Đọc ảnh trong RAM, sửa hướng EXIF và resize chống răng cưa
│   ├── pose_module.py          # Bọc YOLOv8n-pose và chọn chủ thể chính
│   ├── silhouette_module.py    # Backend YOLOv8n-seg, GrabCut và hậu xử lý hình thái học
│   ├── calibration_module.py   # Dò thẻ ID-1 Wrist-ROI CIE Lab Canny và hiệu chuẩn 3 chế độ
│   ├── measurement_module.py   # Trừ cánh tay dẫn hướng tư thế và elip Ramanujan V1/V2/V3
│   ├── segmentation_module.py  # Tách nền áo trải phẳng và trích xuất 11 điểm mốc
│   ├── fit_engine.py           # Chấm điểm cỡ tránh chật và độ tin cậy 4 thành phần
│   ├── warping_module.py       # 3 thuật toán biến dạng Affine, Homography, Delaunay 14 điểm
│   ├── blending_module.py      # Direct, Feather, Pyramid, Poisson, Reinhard và Seam Energy
│   ├── eval_module.py          # Tính sai số chuẩn và làm mờ tự động khuôn mặt / thẻ
│   └── pipeline.py             # Điều phối toàn bộ 9 công đoạn xử lý
├── configs/
│   ├── default.yaml            # Tập trung ngưỡng xử lý, dòng quét và cờ ẩn danh
│   └── size_charts.json        # Bảng cỡ áo đo thật + bảng cỡ chuẩn nam/nữ XS-XL
├── scripts/
│   ├── run_tryon.py            # CLI chạy thử áo một trường hợp
│   └── run_experiments.py      # Kịch bản tái lập 5 thực nghiệm và sinh 9 hình vẽ
├── tests/
│   ├── synthetic_factory.py    # Sinh bộ ảnh tổng hợp 3 góc biết trước tỉ lệ thật
│   ├── test_pipeline_phase1.py # 7 kiểm thử đơn vị và tích hợp Giai đoạn 1
│   └── test_pipeline_phase2.py # 28 kiểm thử biến dạng, hòa trộn và tích hợp Giai đoạn 2
├── data/garments/              # 2 ảnh áo trải phẳng thật (cỡ M xanh, cỡ XL navy)
├── report/
│   ├── report_en.tex / .pdf    # Báo cáo học thuật Tiếng Anh (56 trang)
│   ├── report.tex / .pdf       # Báo cáo Tiếng Việt (56 trang)
│   ├── chapters_en/            # Các chương và phụ lục LaTeX Tiếng Anh
│   ├── chapters/               # Các chương và phụ lục LaTeX Tiếng Việt
│   └── graphics/               # 9 hình kết quả thực nghiệm đã ẩn danh (220 DPI)
├── AI_USAGE.md                 # Bản khai báo minh bạch sử dụng AI (Tiếng Anh)
├── AI_USAGE.vi.md              # Bản khai báo minh bạch sử dụng AI (Tiếng Việt)
├── requirements.txt            # Thư viện Python cố định chạy CPU
└── LICENSE                     # Giấy phép MIT
```

---

## Hướng dẫn chạy nhanh (Quick Start)

### 1. Cài đặt môi trường (Windows PowerShell, CPU-Only)

```powershell
git clone https://github.com/cau26/CO3057-CVProject.git
cd CO3057-CVProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Xác minh tự động không cần ảnh cá nhân (35/35 ca đạt)

```powershell
python -m pytest -v
```

### 3. Chạy thử áo một trường hợp qua CLI

Đặt 3 ảnh tự chụp (`front.jpg`, `side.jpg`, `back.jpg`) vào một thư mục cục bộ (được chặn đẩy lên Git bởi `.gitignore` tại `data/user_private/`):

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

### 4. Tái lập toàn bộ 5 thực nghiệm đối chứng

```powershell
python scripts/run_experiments.py
```

---

## Tài liệu & Khai báo Liêm chính Học thuật

- **Báo cáo Đồ án (Tiếng Anh — Bản nộp CLC):** [`report/report_en.pdf`](report/report_en.pdf) ([Mã nguồn LaTeX](report/report_en.tex))
- **Báo cáo Đồ án (Tiếng Việt):** [`report/report.pdf`](report/report.pdf) ([Mã nguồn LaTeX](report/report.tex))
- **Khai báo Sử dụng Công cụ AI:** [`AI_USAGE.md`](AI_USAGE.md) | [`AI_USAGE.vi.md`](AI_USAGE.vi.md) — Ghi nhận minh bạch vai trò hỗ trợ của AI so với quyết định thiết kế, thu thập dữ liệu thật 100% và kiểm chứng của tác giả.

---

## Tác giả & Giảng viên Hướng dẫn

- **Sinh viên thực hiện:** Nguyễn Hữu Cầu — MSSV `2352129` (HCMUT)
- **Giảng viên hướng dẫn:** TS. Nguyễn Đức Dũng — Khoa Khoa học và Kỹ thuật Máy tính, HCMUT

## Giấy phép

Mã nguồn được phát hành theo giấy phép [MIT License](LICENSE).
