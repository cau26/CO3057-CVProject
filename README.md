# Size-Aware Local Virtual Try-On (CO3057)

Hệ thống thử áo có nhận thức kích cỡ chạy cục bộ hoàn toàn trên CPU theo nguyên tắc *Privacy-by-Design*, dùng Python 3.10 trở lên. Dự án đồ án cá nhân môn Thị giác Máy tính (CO3057), Trường Đại học Bách khoa – ĐHQG TP.HCM.

## Trạng thái hiện tại

Đã hoàn thiện toàn bộ pipeline End-to-End cho cả Giai đoạn 1 và Giai đoạn 2: tiền xử lý chuẩn hóa EXIF trong RAM (`src/preprocessing.py`), ước lượng khung xương đa góc nhìn (`src/pose_module.py`), phân đoạn hình bóng người theo hai backend `yolo_seg` và `grabcut` (`src/silhouette_module.py`), hiệu chuẩn tỉ lệ thật ba chế độ `atm_card`, `height` và `hybrid` tích hợp vùng tìm kiếm theo cổ tay (`src/calibration_module.py`), đo cơ thể đa góc nhìn dùng công thức elip Ramanujan có trừ cánh tay (`src/measurement_module.py`), tách ảnh áo trải phẳng (`src/segmentation_module.py`), gợi ý cỡ áo kèm điểm tin cậy (`src/fit_engine.py`), biến dạng hình học `affine`, `homography`, `delaunay` cho hai chế độ `true_scale` và `auto_stretch` (`src/warping_module.py`), hòa trộn `direct`, `feathering`, `pyramid`, `poisson` kết hợp tùy chọn đồng bộ ánh sáng Reinhard Lab (`src/blending_module.py`), cùng bộ đánh giá định lượng và ẩn danh tự động (`src/eval_module.py`). Toàn bộ **35 unit và integration tests** trong `tests/` đều pass trên dữ liệu tổng hợp; toàn bộ **5 kịch bản thực nghiệm** đã chạy trên 9 bộ ảnh thực tế và sinh 9 hình minh họa đã ẩn danh trong `report/graphics/`. Báo cáo LaTeX trong `report/` hiện đã dựng xong khung và đang trong giai đoạn hoàn thiện nội dung.

## Cấu trúc

```text
CO3057-CVProject/
├── configs/
│   ├── default.yaml               # Cấu hình ngưỡng pose, calibration, đo đạc, warping, blending
│   └── size_charts.json           # Bảng thông số cỡ áo (tshirt_measured_real, male_unisex, female)
├── data/
│   ├── garments/                  # Ảnh áo trải phẳng thật dùng cho thực nghiệm (M, XL)
│   └── user_private/              # [GITIGNORED] Bộ ảnh 3 góc chụp thật & ground_truth.json
├── outputs/                       # [GITIGNORED] Kết quả chạy CLI và bảng JSON/CSV thực nghiệm
├── report/                        # Báo cáo LaTeX (HCMUT template) và 9 hình đã ẩn danh
│   ├── chapters/                  # Các chương ch1..ch6 và appendix_a_code.tex
│   ├── graphics/                  # Hình kết quả thực nghiệm (đã làm mờ mặt & thẻ)
│   └── report.tex
├── scripts/
│   ├── run_tryon.py               # [DONE] CLI chạy thử áo 1 trường hợp và xuất chẩn đoán
│   └── run_experiments.py         # [DONE] Script chạy 5 thực nghiệm hàng loạt và vẽ biểu đồ
├── src/
│   ├── contracts.py               # [DONE] Dataclass contracts trao đổi giữa các module
│   ├── preprocessing.py           # [DONE] Nạp ảnh trong RAM, xoay EXIF, resize, CLAHE
│   ├── pose_module.py             # [DONE] Ước lượng 17 khớp COCO bằng YOLOv8n-pose (CPU)
│   ├── silhouette_module.py       # [DONE] Tách hình bóng người (YOLOv8n-seg / GrabCut + Morphology)
│   ├── calibration_module.py      # [DONE] Hiệu chuẩn tỉ lệ cm/px (ATM ISO ID-1 / Height / Hybrid)
│   ├── measurement_module.py      # [DONE] Đo Vai, Lưng, Dài thân và chu vi V1, V2, V3 đa góc nhìn
│   ├── segmentation_module.py     # [DONE] Tách nền áo trải phẳng và trích xuất 14 điểm mốc áo
│   ├── fit_engine.py              # [DONE] Đánh giá độ vừa vặn XS–XL và tính điểm tin cậy (%)
│   ├── warping_module.py          # [DONE] Biến dạng hình học (Affine, Homography, Delaunay)
│   ├── blending_module.py         # [DONE] Hòa trộn ảnh (Direct, Feathering, Pyramid, Poisson, Lab CT)
│   ├── eval_module.py             # [DONE] Tính sai số MAE, Seam Energy, ẩn danh mặt/thẻ và render
│   └── pipeline.py                # [DONE] Bộ điều phối End-to-End 3 góc nhìn và đo thời gian từng bước
├── tests/
│   ├── synthetic_factory.py       # Sinh ảnh cơ thể 3 góc nhìn, thẻ ATM và áo chuẩn hình học
│   ├── test_pipeline_phase1.py    # 7 kiểm thử Giai đoạn 1 (calibration, đo đạc, fit, affine)
│   └── test_pipeline_phase2.py    # 28 kiểm thử Giai đoạn 2 (homography, delaunay, blending, fallback)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Các tệp trọng số `yolov8n-pose.pt`, `yolov8n-seg.pt` và thư mục `data/user_private/`, `outputs/` đều được cấu hình bỏ qua trong `.gitignore` để bảo vệ quyền riêng tư và giữ kho mã nguồn gọn nhẹ.

## Vai trò các thành phần

| Thành phần | Trách nhiệm |
| --- | --- |
| `src/contracts.py` | Định nghĩa cấu trúc dữ liệu chuẩn cho khung xương, hình bóng, hiệu chuẩn, số đo, độ vừa vặn và kết quả ghép |
| `src/preprocessing.py` | Đọc ảnh định dạng `.jpg/.png/.webp/.bmp` trực tiếp vào bộ nhớ RAM, hiệu chỉnh hướng EXIF và giữ ảnh gốc phục vụ tìm thẻ |
| `src/pose_module.py` | Trích xuất 17 khớp cơ thể và hộp giới hạn chủ thể trên ba ảnh `Front`, `Side`, `Back` bằng `YOLOv8n-pose` |
| `src/silhouette_module.py` | Tách mặt nạ người bằng `YOLOv8n-seg` hoặc baseline cổ điển `GrabCut`, lọc nhiễu bằng hình thái học và giữ thành phần liên thông lớn nhất |
| `src/calibration_module.py` | Tìm thẻ chuẩn `8.56 × 5.398 cm` trong vùng cổ tay độ phân giải cao bằng Canny trên không gian màu CIE Lab, tính tỉ lệ `cm/px` và tự động dự phòng bằng chiều cao |
| `src/measurement_module.py` | Trừ vùng cánh tay theo khung xương, quét bề rộng và độ dày thân trên `Front`, `Side`, `Back`, tính chu vi `V1`, `V2`, `V3` bằng xấp xỉ elip Ramanujan |
| `src/segmentation_module.py` | Tách áo trải phẳng khỏi nền và xác định lưới điểm mốc vai, nách, ngực, eo, gấu áo |
| `src/fit_engine.py` | Đối chiếu số đo cơ thể với bảng kích cỡ trong `configs/size_charts.json`, ưu tiên cỡ không chật và xuất phân rã điểm tin cậy |
| `src/warping_module.py` | Biến dạng áo theo tỉ lệ vật lý thật (`true_scale`) hoặc kéo khít thân (`auto_stretch`) bằng `affine`, `homography` hoặc lưới tam giác `delaunay` |
| `src/blending_module.py` | Hòa trộn áo đã biến dạng lên ảnh `Front` bằng `direct`, `feathering`, `pyramid` hoặc `poisson`, kèm tùy chọn chuyển đổi màu Reinhard Lab |
| `src/eval_module.py` | Tính sai số MAE theo thước dây, `Seam Energy` tại biên áo, làm mờ Gaussian vùng mặt và thẻ, xuất ảnh chẩn đoán và `metrics.json` |
| `src/pipeline.py` | Ghép nối toàn bộ chuỗi xử lý, truyền tỉ lệ từ `Front` sang `Side`/`Back` và ghi nhận thời gian chạy từng giai đoạn |
| `scripts/` | Điểm vào CLI cho người dùng (`run_tryon.py`) và chạy đánh giá định lượng hàng loạt (`run_experiments.py`) |
| `tests/` | Bộ 35 kiểm thử tự động trên dữ liệu tổng hợp không phụ thuộc ảnh thật của người dùng |

## Kiến trúc hệ thống (Architecture)

```mermaid
flowchart TD
    In(["Input: Front, Side, Back + Garment + Optional Height"]) --> Prep["Preprocessing<br/>(RAM Load, EXIF Fix, Resize)"]
    Prep --> Pose["Pose Estimation x3<br/>(YOLOv8n-pose CPU)"]
    Prep --> Sil["Silhouette Segmentation x3<br/>(YOLOv8n-seg / GrabCut + Morphology)"]
    Pose --> Calib["Scale Calibration<br/>(Wrist-ROI Lab Canny ATM / Height / Hybrid)"]
    Sil --> Calib
    Calib --> Guard{"Height Sanity Guard<br/>120..220 cm?"}
    Guard -->|Valid| Meas["Multi-View Measurement<br/>(Arm Subtraction + Ramanujan Ellipse)"]
    Guard -->|Invalid / Missing| Fallback["Height Fallback<br/>(cm/px from Real Height)"]
    Fallback --> Meas
    Prep --> GSeg["Garment Segmentation<br/>(Threshold / GrabCut + 14 Anchors)"]
    Meas --> Fit["Fit Engine<br/>(XS-XL Verdict + Confidence %)"]
    GSeg --> Fit
    Fit --> Warp["Geometric Warping<br/>(True-Scale / Auto-Stretch; Affine / Homography / Delaunay)"]
    Warp --> Blend["Image Blending<br/>(Direct / Feathering / Pyramid / Poisson + Optional Lab CT)"]
    Blend --> Anon["Privacy-by-Design Export<br/>(Face & Card Blur, Diagnostics, metrics.json)"]
```

## Chạy

Mọi lệnh dưới đây chạy trong thư mục `CO3057-CVProject`.

### Chuẩn bị môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu máy chưa cài PyTorch CPU, cài bản CPU trước khi chạy `ultralytics`:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Trong lần chạy đầu tiên có kết nối mạng, `ultralytics` tự động tải hai tệp trọng số nhẹ `yolov8n-pose.pt` (khoảng 6.5 MB) và `yolov8n-seg.pt` (khoảng 6.7 MB) vào thư mục dự án. Từ các lần chạy sau, hệ thống hoạt động hoàn toàn ngoại tuyến.

### Chạy kiểm thử tự động

Bộ 35 kiểm thử sử dụng ảnh tổng hợp sinh bởi `tests/synthetic_factory.py`, không cần bộ ảnh thật trong `data/user_private/`:

```powershell
python -m pytest -v
```

### Chạy thử áo cho một bộ ảnh

```powershell
python scripts/run_tryon.py --help
python scripts/run_tryon.py `
  --front data/user_private/toi_base/front.jpg `
  --side data/user_private/toi_base/side.jpg `
  --back data/user_private/toi_base/back.jpg `
  --garment data/garments/shirt_M_blue.jpg `
  --garment-id tshirt_measured_real `
  --size M `
  --height-cm 170 `
  --calib-mode hybrid `
  --warp-method delaunay `
  --blend-method feathering `
  --compare-baseline `
  --save-output outputs/demo_run
```

Các tùy chọn chính:

- `--calib-mode`: chọn `atm_card`, `height` hoặc `hybrid` (mặc định `hybrid`).
- `--silhouette-method`: chọn `yolo_seg` hoặc `grabcut`.
- `--scale-mode`: chọn `true_scale` (giữ tỉ lệ vật lý thật) hoặc `auto_stretch` (kéo khít thân người làm baseline).
- `--warp-method`: chọn `affine`, `homography` hoặc `delaunay`.
- `--blend-method`: chọn `direct`, `feathering`, `pyramid` hoặc `poisson`; thêm `--use-color-transfer` để bật đồng bộ ánh sáng Reinhard Lab.
- `--garment-id`: chọn bảng cỡ trong `configs/size_charts.json` gồm `tshirt_measured_real`, `tshirt_male_unisex`, `tshirt_female`. Bỏ `--size` nếu muốn hệ thống tự động chọn cỡ gợi ý.

Khi truyền `--save-output`, thư mục đích sẽ chứa các tệp sau (mặt người và nội dung thẻ đã được làm mờ Gaussian mặc định):

- `metrics.json`: toàn bộ số đo, thông tin hiệu chuẩn, điểm tin cậy cỡ áo, `seam_energy` và thời gian từng bước.
- `01_multiview_diagnostics.png`: chẩn đoán khung xương, mặt nạ, vùng thẻ và các đường quét đo trên `Front`, `Side`, `Back`.
- `02_garment_segmentation.png`: ảnh áo trải phẳng, mặt nạ tách nền và các điểm mốc áo.
- `03_tryon_result.png`: ảnh kết quả thử áo đã ẩn danh.
- `04_fit_overlay_dashboard.png`: bảng tổng hợp số đo, nhận định độ vừa vặn và độ tin cậy.
- `05_autostretch_vs_truescale.png`: bảng đối chứng hai chế độ tỷ lệ (khi bật `--compare-baseline`).

### Chạy toàn bộ 5 thực nghiệm đánh giá

Yêu cầu đã đặt đủ 9 bộ ảnh trong `data/user_private/` kèm tệp `ground_truth.json` cho từng thư mục:

```powershell
python scripts/run_experiments.py
```

Lệnh này ghi kết quả JSON/CSV vào `outputs/phase2_experiments/` (gồm `exp1_calibration` đến `exp5_latency_fps` và `summary_all.json`) đồng thời xuất 9 hình minh họa đã ẩn danh vào `report/graphics/`.

## Hiệu chuẩn tỉ lệ thật — Calibration

Module `src/calibration_module.py` hỗ trợ ba chế độ hiệu chuẩn:

1. `atm_card`: khoanh vùng tìm kiếm quanh cổ tay từ `YOLOv8n-pose` trên ảnh gốc độ phân giải cao, chạy biên Canny trên ba kênh màu CIE Lab kết hợp lọc vùng màu da YCrCb và lọc tỉ lệ thẻ so với vai để tìm thẻ chuẩn **ISO/IEC 7810 ID-1** (`8.56 × 5.398 cm`). Tỉ lệ `cm/px` dùng công thức bù góc nghiêng `min(W/L, H/S)` nhằm giảm sai số co ngắn phối cảnh khi xoay thẻ.
2. `height`: tính trực tiếp `cm/px` từ chiều cao thật do người dùng nhập và chiều cao điểm ảnh của hình bóng người.
3. `hybrid`: đối chiếu hai nguồn hiệu chuẩn, cộng trọng số và phát cảnh báo khi độ lệch vượt ngưỡng `hybrid_discrepancy_warn_pct` (mặc định `8.0%`).

Mọi ước lượng từ thẻ phải đi qua bộ kiểm tra chiều cao hợp lệ `[120, 220] cm`. Nếu thẻ bị che một phần, cầm lệch mạnh hoặc không có thẻ trên ảnh, hệ thống tự động hạ cấp an toàn về `height_fallback` khi có `--height-cm`. Trong thực nghiệm trên hai chủ thể chuẩn, chế độ `hybrid` đạt MAE tổng thể `5.24 cm` và `5.25 cm`; ba ca kiểm tra khắc nghiệt (thẻ bị che, tư thế không chuẩn, không có thẻ) đều kích hoạt `height_fallback` an toàn thay vì trả tỉ lệ sai lệch. Hạn chế còn tồn tại là độ chính xác của `atm_card` vẫn nhạy với góc nghiêng mặt phẳng thẻ lớn và ánh sáng lóa mạnh trên bề mặt nhựa.

## Đo cơ thể đa góc nhìn & Gợi ý cỡ áo — Measurement & Fit Engine

Module `src/measurement_module.py` truyền chiều cao ước lượng từ góc `Front` sang `Side` và `Back` để tự chuẩn hóa tỉ lệ cho từng ảnh mà không cần cầm thẻ ở các góc sau. Mặt nạ thân được loại bỏ vùng hai cánh tay dọc theo các đoạn khớp `shoulder -> elbow -> wrist` trước khi quét chiều rộng và bề dày tại ba mức `chest_y_ratio=0.32`, `waist_y_ratio=0.68`, `hip_y_ratio=1.00`, sau đó ước lượng chu vi `V1`, `V2`, `V3` bằng công thức elip Ramanujan.

Sử dụng nhanh trong Python:

```python
from src.pipeline import SizeAwareTryOnPipeline

pipeline = SizeAwareTryOnPipeline()
result, _ = pipeline.run(
    front="data/user_private/toi_base/front.jpg",
    side="data/user_private/toi_base/side.jpg",
    back="data/user_private/toi_base/back.jpg",
    garment="data/garments/shirt_M_blue.jpg",
    garment_id="tshirt_measured_real",
    height_cm=170.0,
    calib_mode="hybrid",
    warp_method="delaunay",
    blend_method="feathering",
)
print(result.fit.summary_text)
```

Lưu ý và giới hạn thực tế:

- Kết quả đo từ ảnh 2D phản ánh đường bao bên ngoài của trang phục đang mặc. Thực nghiệm cho thấy mặc áo rộng thụng làm chu vi eo `V2` bị phóng đại thêm `+36.04 cm` đến `+38.39 cm` so với thước dây và đẩy cỡ gợi ý từ `S/M` lên `XL`. Do đó đầu vào tiêu chuẩn yêu cầu trang phục gọn sát người và đứng tách nhẹ tay khỏi hông.
- Backend `grabcut` cổ điển chạy chậm hơn `yolo_seg` khoảng 85–88 lần trên CPU (`19.6–22.1 s` so với `0.23–0.25 s` cho 3 góc) và dễ dính hậu cảnh phức tạp khi nền gần màu quần áo.
- Phạm vi hiện tại chỉ hỗ trợ áo thân trên từ ảnh tĩnh; phần quần và luồng webcam thời gian thực nằm ngoài phạm vi phiên bản này.

## Biến dạng hình học & Hòa trộn — Warping & Blending

Khác với cách kéo áo khít vào khung thân (`auto_stretch`) khiến các cỡ `S`, `M`, `XL` hiển thị cùng kích thước điểm ảnh, chế độ `true_scale` tính kích thước mục tiêu trực tiếp từ thông số áo theo `cm` chia cho `cm_per_px_front`, giúp người dùng phân biệt rõ cỡ chật, vừa và rộng ngay trên ảnh thử.

Tóm tắt đánh đổi đo được trên CPU với chủ thể 1 (`toi_base`, cỡ M, lưới `delaunay`):

| Cấu hình | Thời gian ghép | Seam Energy | Ghi chú chất lượng thị giác |
| --- | --- | --- | --- |
| `direct` | `172.2 ms` | `279.77` | Biên cắt cứng, lộ đường nối rõ |
| `feathering` | `164.6 ms` | `215.07` | Biên mềm, giữ trung thực màu nhuộm gốc của áo |
| `feathering` + Reinhard CT | `407.1 ms` | `133.38` | Giảm tương phản biên nhưng dễ ngả màu theo ánh sáng nền |
| `pyramid` | `412.8 ms` | `54.62` | Biên rất mượt nhưng xuất hiện quầng màu nhẹ quanh viền |
| `poisson` | `256.8 ms` | `49.61` | Chỉ số biên thấp nhất nhưng bị lem màu da và hậu cảnh vào thân áo |

Về hiệu năng tổng thể trên CPU khi chạy ấm: luồng khởi tạo 3 góc mất trung bình `1,816.8 ms` (`0.55 FPS`), trong đó tiền xử lý và tách hình bóng 3 góc chiếm gần 60% thời gian; luồng thử áo 1 góc `Front` đạt `296.6 ms` (`3.37 FPS` với `feathering`) và đổi cỡ áo trên cùng ảnh mất `205.7 ms` (`4.86 FPS`). Vì phương pháp sử dụng biến dạng 2D từ ảnh trải phẳng thay vì mô phỏng vải 3D hay mô hình sinh khuếch tán, ảnh thử không tái tạo nếp nhăn vật lý theo độ căng vải và chưa xử lý che khuất khi cánh tay đưa ra trước thân áo.

## Quyền riêng tư & Dữ liệu — Privacy-by-Design

- Toàn bộ pipeline chỉ chạy cục bộ trên CPU, không gửi ảnh lên dịch vụ đám mây.
- Ảnh đầu vào được nạp trực tiếp vào bộ nhớ RAM bằng `src/preprocessing.py`; hệ thống không tự sao chép ảnh gốc của người dùng sang thư mục tạm hay thư mục xuất.
- Mọi ảnh chẩn đoán và ảnh kết quả xuất qua `src/eval_module.py` đều mặc định làm mờ Gaussian vùng khuôn mặt theo khớp mắt–mũi–tai và vùng bên trong thẻ ATM trước khi ghi ra đĩa.
- Bộ ảnh thật trong `data/user_private/` và toàn bộ `outputs/` được chặn bởi `.gitignore` để không bao giờ đẩy lên kho công khai.
