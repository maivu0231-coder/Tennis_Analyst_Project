# Tennis Analyst Project

Dự án computer vision phân tích video tennis: phát hiện và theo dõi người chơi, phát hiện bóng, nhận diện keypoint sân và trực quan hóa vị trí trên sơ đồ sân thu nhỏ.

Pipeline chính nằm trong `main.py`. Video đã chú thích được ghi vào `Outputs/`; video và ảnh trong thư mục này có thể đưa lên Git. Dữ liệu trong `Inputs/` được loại trừ khỏi Git.

## Mục lục

- [Tennis Analyst Project](#tennis-analyst-project)
  - [Mục lục](#mục-lục)
  - [Tổng quan](#tổng-quan)
  - [Tính năng](#tính-năng)
  - [Kiến trúc pipeline](#kiến-trúc-pipeline)
  - [Model và kết quả đánh giá](#model-và-kết-quả-đánh-giá)
    - [Model](#model)
    - [Ball detection](#ball-detection)
    - [Tennis-court keypoint](#tennis-court-keypoint)
  - [Yêu cầu](#yêu-cầu)
  - [Cài đặt](#cài-đặt)
  - [Cấu hình và chạy](#cấu-hình-và-chạy)
    - [Stub/cache](#stubcache)
  - [Model và cache](#model-và-cache)
  - [Cấu trúc project](#cấu-trúc-project)
  - [Giới hạn](#giới-hạn)
  - [Khắc phục sự cố](#khắc-phục-sự-cố)
  - [Tham khảo](#tham-khảo)

## Tổng quan

Project đọc video theo từng lô để chạy detection và tracking, sau đó đọc video theo luồng từng frame để vẽ kết quả. Hai detector YOLO xử lý người chơi và bóng; model EfficientNet-B2 dự đoán 14 keypoint sân. Các keypoint được dùng để tính homography và chiếu vị trí người chơi, bóng lên mini court.

Video đầu ra có bounding box và ID người chơi, bounding box bóng cùng sơ đồ sân thu nhỏ. Kết quả phụ thuộc chất lượng video, model và các keypoint dự đoán.
![ảnh demo kết quả](Images/image.png)
## Tính năng

- Phát hiện người bằng YOLO11s và theo dõi ID bằng ByteTrack.
- Lọc detection theo chuyển động và chọn tối đa hai người chơi trong mỗi frame dựa trên khoảng cách đến keypoint sân.
- Phát hiện bóng bằng một checkpoint YOLO riêng; lọc candidate theo confidence, kích thước, tỷ lệ khung hình và chuyển động.
- Nội suy vị trí bóng ở các frame bị thiếu detection.
- Dự đoán 14 keypoint sân bằng EfficientNet-B2 với Linear head 28 đầu ra (14 cặp tọa độ x/y).
- Tính homography bằng OpenCV RANSAC và vẽ vị trí người chơi/bóng lên mini court.
- Lưu kết quả trung gian dạng stub để dùng lại khi chạy lại pipeline.
- Đọc và ghi video theo luồng ở bước annotation để hạn chế bộ nhớ dùng cho các frame video.

## Kiến trúc pipeline

```text
Video đầu vào
   ├─ PlayerTracker (YOLO11s + ByteTrack) ──► detection và ID người chơi
   ├─ KeypointTracker (EfficientNet-B2) ────► 14 keypoint sân mỗi frame
   ├─ filter_player ─────────────────────────► tối đa hai người chơi mỗi frame
   ├─ BallTracker (YOLO11s) ─────────────────► detection và track bóng
   ├─ Ball interpolation ────────────────────► lấp một số frame bóng bị mất
   ├─ MiniCourt / homography RANSAC ─────────► vị trí trên sơ đồ sân
   └─ Annotation ───────────────────────────► video trong Outputs/
```

`MiniCourt` hiện tính phép chiếu từ keypoint của frame đầu tiên. Pipeline chưa cập nhật homography theo chuyển động hoặc thay đổi góc camera trong video.

## Model và kết quả đánh giá

### Model

| Model/checkpoint | Vai trò |
|---|---|
| `src/Models/yolo11s.pt` | YOLO11s dùng phát hiện người chơi. |
| `src/Models/ball.pt` | Checkpoint YOLO11s dùng phát hiện bóng. |
| `src/Models/kp.pth` | Trọng số model keypoint EfficientNet-B2 với Linear head 28 đầu ra. |
| `src/Models/best.pt` | Checkpoint bổ sung; pipeline hiện tại không tham chiếu trực tiếp đến file này. |

Khi gọi `predict()` mà không truyền `imgsz`, Ultralytics dùng kích thước inference mặc định 640. Trong tracker bóng, `predict()` nhận `conf=0.1`, sau đó candidate được lọc tiếp bằng ngưỡng confidence `0.35`.

### Ball detection

| Metric | Kết quả |
|---|---:|
| Precision | 0.9923898891489248 |
| Recall | 1.0 |
| mAP50 | 0.995 |
| mAP50-95 | 0.5444909090909091 |

### Tennis-court keypoint

Model dùng EfficientNet-B2 làm backbone và Linear head dự đoán 28 giá trị tọa độ cho 14 keypoint.

| Metric | Kết quả |
|---|---:|
| MAE | 56.7767 px |
| RMSE | 62.4694 px |
| Mean Euclidean Error | 84.2167 px |
| PCK@5 | 0.00% |
| PCK@10 | 0.00% |
| PCK@20 | 0.01% |
| Inference time | 114.97 ms/image |
| FPS | 8.70 |

Các số liệu trên là kết quả đánh giá được ghi nhận cho từng model riêng; chúng không phải đánh giá độ chính xác tổng thể của pipeline. Thông tin về cấu hình đánh giá và phần cứng không được lưu đầy đủ trong project. Chưa có metric đánh giá player được ghi nhận ở đây.

## Yêu cầu

- Python 3.10 trở lên.
- Các package trong `requirements.txt`.
- Các checkpoint model trong `src/Models/`.
- Video đầu vào OpenCV có thể đọc được.
- GPU NVIDIA/CUDA là tùy chọn; CPU có thể chạy chậm hơn.

## Cài đặt

Mở terminal tại thư mục gốc project:

```powershell
python -m venv .venv
```

Kích hoạt môi trường:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Cài PyTorch và Torchvision tương thích với hệ điều hành/CUDA từ hướng dẫn cài đặt PyTorch, sau đó cài các dependency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu pip cài PyTorch/Torchvision không phù hợp với máy, cài lại hai package này theo cấu hình CPU hoặc CUDA được PyTorch hỗ trợ.

## Cấu hình và chạy

1. Đặt video cục bộ vào `Inputs/`, ví dụ `Inputs/input_video.mp4`. Nội dung trong thư mục này không được Git theo dõi.
2. Mở `main.py` và sửa đường dẫn input/output, model và stub cho phù hợp với thư mục project. Các đường dẫn mẫu hiện tại bắt đầu bằng `Personal_Project/Tennis_Analyst_Project_v2/...` và được tính từ working directory.
3. Dùng các đường dẫn tương đối từ thư mục gốc project, ví dụ:

```python
input_video_path = "Inputs/input_video.mp4"
output_video_path = "Outputs/output_video.mp4"

player_tracker = PlayerTracker(model_path="src/Models/yolo11s.pt")
ball_tracker = BallTracker(model_path="src/Models/ball.pt")
keypoint_tracker = KeypointTracker(model_path="src/Models/kp.pth")
```

Ở các lời gọi tracker trong `main.py`, đặt stub path vào `src/Stubs/`, ví dụ `src/Stubs/player_stub.pt`, `src/Stubs/ball_stub.pt` và `src/Stubs/keypoint_stub.pt`.

Chạy từ thư mục gốc project:

```bash
python main.py
```

Video kết quả được ghi theo `output_video_path`; thư mục `Outputs/` không bị `.gitignore` loại trừ, nên có thể commit video và ảnh kết quả.

### Stub/cache

Trong `main.py`, các tracker được gọi với `use_stub=True`:

- Nếu stub tồn tại và tương thích, tracker đọc dữ liệu cache thay vì chạy inference lại.
- Nếu stub chưa tồn tại, tracker chạy inference và ghi kết quả vào stub path.
- Đặt `use_stub=False` để chạy inference mới và không đọc/ghi stub.

Khi đổi video, model, thông số inference hoặc logic tracking, dùng stub path mới hoặc đặt `use_stub=False` để tránh dùng cache cũ. Stub là dữ liệu pickle, không phải trọng số model. Tracker vẫn khởi tạo model từ checkpoint khi tạo đối tượng.

`batch_size` điều khiển số frame xử lý mỗi lần. Nếu thiếu bộ nhớ, giảm giá trị này.

## Model và cache

Các checkpoint cần thiết nằm trong `src/Models/`; cache được đặt trong `src/Stubs/`. Repository cũng có mã đánh giá và một số dữ liệu huấn luyện trong `Training/`. Video/ảnh đầu vào để chạy pipeline nên đặt trong `Inputs/` và không được commit.

## Cấu trúc project

```text
.
├── Inputs/                 # Media đầu vào cục bộ, bị Git bỏ qua
├── Outputs/                # Video/ảnh kết quả, có thể commit
├── src/
│   ├── Constant/           # Kích thước sân tennis
│   ├── Mini_Court/         # Homography và sơ đồ sân thu nhỏ
│   ├── Models/             # Checkpoint model
│   ├── Stubs/              # Cache tracking
│   ├── Tracker/            # Player, ball và keypoint tracker
│   └── Ultils/             # Hàm đọc/ghi video
├── Training/               # Mã, dữ liệu và kết quả đánh giá
├── main.py                 # Điều phối pipeline
├── requirements.txt        # Python dependencies
└── README.md
```

Tên thư mục `Ultils` được giữ như trong source code.

## Giới hạn

- Homography dựa trên 14 keypoint của frame đầu tiên; khi camera lia, zoom hoặc đổi góc, vị trí mini court ở các frame sau có thể lệch.
- Chọn player dùng khoảng cách pixel từ điểm chân bounding box tới keypoint sân; đây là heuristic, không phải nhận diện vị trí sân đã hiệu chỉnh phối cảnh.
- Nội suy bóng tạo vị trí ước lượng ở frame không có detection trực tiếp.
- Kết quả keypoint hiện có sai số trung bình lớn và PCK@20 thấp; phép chiếu mini court có thể bị ảnh hưởng đáng kể.
- Chất lượng tracking và annotation phụ thuộc video, model và cache được dùng.
- Bước đọc/ghi video theo luồng giảm lượng frame giữ trong bộ nhớ, nhưng track của toàn video vẫn được lưu trong bộ nhớ.

## Khắc phục sự cố

| Vấn đề | Cách kiểm tra |
|---|---|
| Không tìm thấy checkpoint | Kiểm tra `model_path` tương đối với thư mục đang chạy; model nằm trong `src/Models/`. |
| Không mở được video | Kiểm tra `input_video_path`, codec và khả năng đọc video của OpenCV. |
| Không tìm thấy module trong `src` | Chạy `python main.py` từ thư mục gốc project để Python nhận diện package `src`. |
| Kết quả cũ xuất hiện | Đổi stub path hoặc đặt `use_stub=False` để inference lại. |
| Thiếu bộ nhớ | Giảm `batch_size`; thử video ngắn hoặc độ phân giải thấp hơn. |
| Mini court bị lệch | Kiểm tra keypoint frame đầu, góc camera và homography. |

## Tham khảo

- [Ultralytics](https://docs.ultralytics.com/)
- [OpenCV](https://docs.opencv.org/)
- [PyTorch](https://pytorch.org/get-started/locally/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Supervision](https://supervision.roboflow.com/)
