# Attendance Vision Lab · v2

Bản mẫu điểm danh nhận diện khuôn mặt chạy tại máy, **portfolio prototype được xây với hỗ trợ AI trong tháng 12/2026**. Chưa được triển khai cho tổ chức hoặc đánh giá độ chính xác trên tập người dùng thực.

## Tính năng

- YuNet phát hiện một khuôn mặt, kiểm tra kích thước, độ sáng và độ nét.
- Kiểm tra độ nghiêng roll và độ lệch mũi theo đường mắt; đây là heuristic hình học 2D, không phải ước lượng yaw/pitch 3D.
- Đăng ký 1–5 ảnh, kiểm tra độ nhất quán cosine giữa mẫu rồi tính template trung bình đã chuẩn hóa. Mẫu và template được thay thế trong cùng transaction.
- Căn chỉnh và tạo embedding SFace 128 chiều, chuẩn hóa rồi so sánh cosine.
- Ngưỡng độ tương đồng và khoảng cách giữa hai ứng viên giúp trả `unknown` khi không đủ chắc chắn.
- Xác nhận ba khung hình khác nhau liên tiếp, có TTL và giới hạn số session; không cộng lại cùng bytes ảnh trong một chuỗi xác nhận.
- SQLite `UNIQUE(person_id, day)` chống chấm công trùng trong ngày theo múi giờ UTC+7.
- Lưu embedding với fingerprint của model; chỉ đối sánh embedding có cùng phiên bản.
- API token, xác nhận sự đồng ý khi đăng ký, xóa người kèm nhật ký, xuất CSV có xử lý ô bắt đầu bằng ký tự công thức.
- Không ghi ảnh gốc vào DB hoặc gửi ảnh đến dịch vụ AI bên ngoài. Model tải từ OpenCV Zoo.

**Nhiều khung hình không phải kiểm tra sống.** Ảnh chụp, màn hình và video phát lại có thể đánh lừa bản mẫu. Không dùng ứng dụng để quyết định chấm công, kiểm soát ra vào hoặc đánh giá con người trong thực tế.

## Chạy nhanh trên Windows

Python 3.12 trở lên. Từ thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_models.py
$env:ATTENDANCE_TOKEN="choose-your-own-local-token"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Mở http://127.0.0.1:8001, nhập token đã chọn. Đăng ký ảnh của chính bạn hoặc người đã đồng ý; sau đó bấm bật camera và xác nhận. Trình duyệt chỉ bật camera khi người dùng cho phép. Linux/macOS: dùng `source .venv/bin/activate`.

Không có token: API dữ liệu trả 503. Thiếu model: trang web vẫn mở nhưng API xử lý ảnh trả hướng dẫn tải model.

Ứng dụng không tự nạp file `.env` khi chạy trực tiếp. Với Docker, tạo `.env` từ `.env.example`, điền `ATTENDANCE_TOKEN`, tải model trên máy rồi chạy `docker compose up --build`. Compose chỉ bind loopback; cấu hình Docker chưa được thực thi trong lần xác minh ban đầu.

## Kiến trúc

```mermaid
flowchart LR
 A[Browser photo / camera] --> B[API token + upload limits]
 B --> C[YuNet + image quality gate]
 C --> D[Align + SFace embedding]
 D --> E[Cosine threshold + ambiguity margin]
 E --> F[Unknown]
 E --> G[Three-frame gate + TTL]
 G --> H[SQLite daily unique attendance]
 H --> I[CSV / local dashboard]
```

Model được tải tại revision cố định, ghi checksum trong `models/manifest.json`. `models/`, `data/`, ảnh và token đều bị loại khỏi Git. Đối sánh chỉ dùng model version trùng khớp. Khi thay model phải đăng ký lại; dữ liệu cũ không tự chuyển đổi.

## Kiểm thử

```powershell
python -m pytest -q
```

33 unit/API tests dùng vector tổng hợp và engine giả lập để kiểm tra chuẩn hóa, từ chối người lạ, mơ hồ, replay cùng frame, TTL, giới hạn session, model version, UTC+7, idempotency, xóa cascade, CSV, auth, consent, batch enrollment, mẫu không nhất quán, hình học landmarks và 24 yêu cầu ghi điểm danh đồng thời chỉ tạo một bản ghi.

Các test này **không đo độ chính xác nhận diện**. Kiểm tra riêng với model thật và ảnh công khai được ghi trong `VALIDATION.md`. Webcam và chống giả mạo cần đánh giá độc lập trước mọi ứng dụng thực tế.

Sau khi tải model, có thể tái hiện smoke test bằng `python smoke_model.py`. Script tải một ảnh NASA công khai vào bộ nhớ, dùng database tạm và kiểm tra luồng inference/điểm danh; không lưu ảnh hoặc embedding vào repo.

### Đánh giá nhận diện và hiệu chuẩn ngưỡng

```powershell
python prepare_demo.py
python evaluate.py data/public-demo/manifest.json --output reports/public-demo.json
```

`evaluate.py` nhận manifest tùy chọn: các identity enrollment có nhiều ảnh, probes gắn nhãn người đã đăng ký hoặc `null` cho unknown, và split `calibration`/`test`. Ngưỡng chỉ chọn trên calibration; báo cáo test gồm tỷ lệ nhận đúng, false accept cho unknown, false reject, nhận sai identity, quality rejection và P50/P95. Có thể đặt `MATCH_THRESHOLD`/`MATCH_MARGIN` cho server sau khi đánh giá dữ liệu phù hợp.

Bộ demo dùng 4 ảnh chân dung NASA công khai, 3 identity đăng ký và 1 identity unknown, tạo 32 biến thể ảnh (8 calibration/24 test). **Đây là thử nghiệm biến đổi cùng ảnh gốc**, chưa phải kiểm tra trên các lần chụp độc lập hay dân số thực. Ảnh, embedding và DB không được đưa lên Git. Xem [báo cáo](BENCHMARK.md).

API mới `POST /api/enroll/batch` nhận `files` (1–5 ảnh) cùng `person_id`, `name`, `consent`. API một ảnh cũ vẫn hoạt động; frontend đã dùng endpoint batch.

## Dữ liệu và bảo mật

Embedding vẫn là dữ liệu sinh trắc, dù không lưu ảnh gốc. Chỉ dùng dữ liệu có sự đồng ý và giữ DB trên máy được bảo vệ. Token trong giao diện chỉ giữ trong bộ nhớ trang. Không public server; bản mẫu chưa có TLS, RBAC, mã hóa DB, rate limiting hoặc audit log. Endpoint xóa xóa embedding và lịch sử tương ứng; người vận hành vẫn cần xử lý bản backup riêng nếu có.

## Model và nguồn tham khảo

- [OpenCV Zoo: YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [OpenCV Zoo: SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- Script tải kèm LICENSE của từng model; mã ứng dụng có giấy phép riêng, không thay thế giấy phép model.
- [scikit-image astronaut sample](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut): ảnh NASA công khai, chỉ sử dụng để smoke test nếu chạy script xác minh; không phải người dùng thật của hệ thống.

Mã ứng dụng được tạo mới; không sao chép repository của ứng viên trong CV tham khảo.
