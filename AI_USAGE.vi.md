<div align="center">

🌐 [English](AI_USAGE.md) | **Tiếng Việt**

# Khai báo Sử dụng Công cụ AI (AI Usage Disclosure)

</div>

Tài liệu này ghi nhận minh bạch phạm vi, mục đích và quy trình kiểm chứng khi sử dụng các công cụ trí tuệ nhân tạo hỗ trợ trong quá trình thực hiện đồ án cá nhân môn **Thị giác Máy tính (CO3057)** tại Trường Đại học Bách khoa – ĐHQG TP.HCM.

- **Đề tài:** Size-Aware Local Virtual Try-On with True-Scale Calibration
- **Tác giả:** Nguyễn Hữu Cầu (MSSV: `2352129`)
- **Giảng viên hướng dẫn:** TS. Nguyễn Đức Dũng
- **Kho lưu trữ:** `https://github.com/cau26/CO3057-CVProject`

## 1. Công cụ AI đã sử dụng

- **Trợ lý lập trình AI trong môi trường phát triển cục bộ (Antigravity / Gemini):** Dùng để hỗ trợ tổng hợp tài liệu bài giảng, hỗ trợ thiết kế kiến trúc phần mềm theo yêu cầu do tác giả mô tả, viết kiểm thử đơn vị, gỡ lỗi hình học xử lý ảnh và hỗ trợ định dạng bản thảo LaTeX.
- **Mô hình sinh ảnh hỗ trợ hướng dẫn chụp mẫu (chỉ lưu ngoài kho mã nguồn):** Dùng để tạo 3 ảnh minh họa tư thế đứng và 2 sơ đồ vị trí đo thước dây nhằm giúp tác giả chuẩn hóa thao tác chụp ảnh và đo cơ thể thực tế; các ảnh này **không** được đưa vào tập kiểm thử hay số liệu thực nghiệm của báo cáo.

## 2. Phân định trách nhiệm và phạm vi sử dụng

| Hạng mục công việc | Vai trò của công cụ AI | Vai trò quyết định và kiểm chứng của tác giả |
| :--- | :--- | :--- |
| **Tổng hợp kiến thức môn học** | Tóm tắt các kỹ thuật từ 12 bộ slide bài giảng CO3057 vào bản đồ kiến thức tham khảo | Cung cấp tài liệu lớp, chọn lọc kỹ thuật áp dụng đúng phạm vi đồ án và kiểm tra lại công thức |
| **Định hướng đề tài & Thiết kế hệ thống** | Hỗ trợ thiết kế kiến trúc phần mềm, hợp đồng dữ liệu và chi tiết hóa công thức dựa theo yêu cầu do tác giả mô tả | Mô tả toàn bộ ý tưởng, yêu cầu và định hướng thiết kế: đầu vào 3 góc nhìn (`Front`, `Side`, `Back`), hiệu chuẩn đa chế độ (`atm_card`, `height`, `hybrid`), ưu tiên cỡ không chật, xử lý 100% cục bộ trên CPU và kiến trúc hướng chủ thể trước |
| **Thu thập dữ liệu thật & Ground Truth** | **Không tham gia (0% dữ liệu sinh bởi AI)** | Tự chụp toàn bộ 27 ảnh 3 góc nhìn trong phòng ở thực tế (9 trường hợp trên 2 chủ thể), chụp 2 ảnh áo trải phẳng thật và tự đo thước dây toàn bộ 7 chỉ số cơ thể cùng 3 cỡ áo `S`, `M`, `XL` |
| **Hiện thực mã nguồn & Kiểm thử** | Hỗ trợ viết mã Python cho các mô-đun trong `src/`, hai CLI trong `scripts/` và 35 kiểm thử tự động trong `tests/` | Tự chạy cài đặt môi trường, thực thi kiểm thử và chạy thực nghiệm trên máy cá nhân; trực tiếp đánh giá ảnh đầu ra để chỉ đạo sửa các lỗi thực tế (nhận nhầm nền phòng, ngón tay che thẻ, dính cánh tay vào vòng ngực, lem màu khi hòa trộn Poisson) |
| **Viết báo cáo LaTeX & Tài liệu** | Hỗ trợ dựng khung LaTeX theo mẫu tác giả cung cấp, kiểm tra tham chiếu chéo, biên soạn bản thảo theo văn phong yêu cầu và rà soát lỗi chính tả/định dạng | Đặt quy chuẩn văn phong (viết top-down, tránh thổi phồng, tránh mở ngoặc rườm rà), đọc duyệt từng chương, loại bỏ nội dung dư thừa hoặc lệch domain và chỉnh sửa nội dung cuối cùng |

## 3. Quy trình kiểm chứng kết quả và liêm chính dữ liệu

- **Không bịa đặt số liệu:** Mọi giá trị MAE, IoU, `Seam Energy`, kích thước pixel và độ trễ CPU trong báo cáo đều được trích trực tiếp từ tệp kết quả chạy thật `outputs/phase2_experiments/summary_all.json` và `pytest` (`35/35 pass`) trên máy tính cá nhân của tác giả.
- **Không bịa đặt trích dẫn:** Toàn bộ tài liệu tham khảo (Szeliski, OpenCV, Canny, Burt & Adelson, Reinhard, Pérez, Rother, Ramanujan, ISO/IEC 7810, YOLOv8, CP-VTON, VITON-HD, HR-VITON, IDM-VTON) đều là công trình thực và mọi số liệu của bài báo liên quan ở Chương 2 đều ghi rõ thuộc bài báo gốc.
- **Bảo vệ quyền riêng tư:** Ảnh chụp cá nhân trong `data/user_private/` không được đẩy lên kho lưu trữ công khai (bị chặn bởi `.gitignore`); toàn bộ 9 hình minh họa xuất vào `report/graphics/` đã qua bước làm mờ Gaussian vùng khuôn mặt và nội dung bên trong thẻ ATM.

## 4. Cam kết của tác giả

Tác giả đã trực tiếp rà soát, chạy thử, hiểu rõ cơ chế hoạt động của toàn bộ mã nguồn, công thức toán học cùng kết quả thực nghiệm, và chịu hoàn toàn trách nhiệm học thuật đối với nội dung của mã nguồn cũng như báo cáo đồ án.
