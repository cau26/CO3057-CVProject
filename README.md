# CO3057-CVProject: Size-Aware Local Virtual Try-On

Hệ thống thử áo có nhận thức kích cỡ chạy **100% cục bộ trên CPU** (*Privacy-by-Design*), kết hợp ước lượng số đo cơ thể đa góc nhìn (`Front`, `Side`, `Back`), hiệu chuẩn tỉ lệ thật bằng thẻ chuẩn quốc tế **ISO/IEC 7810 ID-1** (`8.56 × 5.398 cm`) hoặc chiều cao thực tế, gợi ý cỡ áo kèm độ tin cậy và hiển thị thử áo giữ nguyên tỉ lệ vật lý (**True-Scale**).

## Cài đặt nhanh

```powershell
pip install -r requirements.txt
```

*(Nếu máy đã có sẵn OpenCV, NumPy, SciPy, PyTorch, chỉ cần cài `pip install ultralytics`.)*

## Chạy thử nghiệm (Phase 1 CLI)

```powershell
python scripts/run_tryon.py `
  --front data/user_private/front.jpg `
  --side data/user_private/side.jpg `
  --back data/user_private/back.jpg `
  --garment data/garments/tshirt.png `
  --garment-id tshirt_male_unisex `
  --height-cm 172 `
  --calib-mode hybrid `
  --compare-baseline `
  --save-output outputs/demo_run
```

## Chạy kiểm thử tự động (Synthetic End-to-End)

```powershell
pytest -v
```
