[English](README.md) | [Tiếng Việt](README.vi.md)

# Tennis Analyst Project

Dự án Computer Vision phân tích video tennis: phát hiện và theo dõi người chơi, phát hiện bóng, nhận diện keypoint sân và trực quan hóa vị trí trên sơ đồ sân thu nhỏ.

Pipeline chính được triển khai trong `main.py`. Video đã chú thích được lưu vào `Outputs/`; video và hình ảnh trong thư mục này có thể được commit lên Git. Dữ liệu trong `Inputs/` được loại trừ khỏi Git.

## Mục lục

- [Tennis Analyst Project](#tennis-analyst-project)
  - [Mục lục](#mục-lục)
  - [Tổng quan](#tổng-quan)
  - [Tính năng](#tính-năng)
  - [Kiến trúc pipeline](#kiến-trúc-pipeline)
  - [Model và kết quả đánh giá](#model-và-kết-quả-đánh-giá)
    - [Các model](#các-model)
    - [Phát hiện bóng](#phát-hiện-bóng)
    - [Keypoint sân tennis](#keypoint-sân-tennis)
  - [Yêu cầu](#yêu-cầu)
  - [Cài đặt](#cài-đặt)
  - [Cấu hình và chạy](#cấu-hình-và-chạy)
    - [Stub/Cache](#stubcache)
  - [Model và cache](#model-và-cache)
  - [Cấu trúc project](#cấu-trúc-project)
  - [Giới hạn](#giới-hạn)
  - [Khắc phục sự cố](#khắc-phục-sự-cố)
  - [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Tổng quan

Project đọc video theo từng batch để thực hiện detection và tracking, sau đó đọc video theo từng frame để trực quan hóa kết quả. Hai model YOLO xử lý việc phát hiện người chơi và bóng, trong khi model EfficientNet-B2 dự đoán 14 keypoint của sân. Các keypoint này được sử dụng để tính toán homography và chiếu vị trí người chơi, bóng lên sơ đồ sân thu nhỏ (mini-court).

Video đầu ra bao gồm bounding box và ID của người chơi, bounding box của bóng cùng sơ đồ sân thu nhỏ. Kết quả phụ thuộc vào chất lượng video, hiệu suất model và các keypoint được dự đoán.

![Ảnh demo kết quả](Images/image.png)

## Tính năng

- Phát hiện người chơi bằng YOLO11s và theo dõi ID bằng ByteTrack.
- Lọc detection dựa trên chuyển động và chọn tối đa hai người chơi trong mỗi frame dựa trên khoảng cách đến các keypoint của sân.
- Phát hiện bóng bằng một checkpoint YOLO riêng; lọc các candidate dựa trên confidence, kích thước, tỷ lệ khung hình và chuyển động.
- Nội suy vị trí bóng tại các frame bị thiếu detection.
- Dự đoán 14 keypoint sân bằng EfficientNet-B2 với Linear head tạo ra 28 đầu ra (14 cặp tọa độ x/y).
- Tính toán homography bằng OpenCV RANSAC và chiếu vị trí người chơi/bóng lên mini-court.
- Lưu kết quả trung gian dưới dạng stub để tái sử dụng khi chạy lại pipeline.
- Đọc và ghi video theo từng frame trong bước annotation nhằm giảm lượng bộ nhớ sử dụng cho các frame video.

## Kiến trúc pipeline

```text
Video đầu vào
   ├─ PlayerTracker (YOLO11s + ByteTrack) ──► Detection và ID người chơi
   ├─ KeypointTracker (EfficientNet-B2) ────► 14 keypoint sân trên mỗi frame
   ├─ filter_player ─────────────────────────► Tối đa hai người chơi mỗi frame
   ├─ BallTracker (YOLO11s) ─────────────────► Phát hiện và theo dõi bóng
   ├─ Ball interpolation ────────────────────► Bù một số frame bị thiếu vị trí bóng
   ├─ MiniCourt / homography RANSAC ─────────► Vị trí trên sơ đồ sân thu nhỏ
   └─ Annotation ───────────────────────────► Video được lưu trong Outputs/
```

Hiện tại, `MiniCourt` tính toán phép chiếu dựa trên các keypoint của frame đầu tiên. Pipeline chưa cập nhật homography để xử lý chuyển động hoặc thay đổi góc camera trong suốt video.

## Model và kết quả đánh giá

### Các model

| Model/Checkpoint | Vai trò |
|---|---|
| `src/Models/yolo11s.pt` | YOLO11s được sử dụng để phát hiện người chơi. |
| `src/Models/ball.pt` | Checkpoint YOLO11s được sử dụng để phát hiện bóng. |
| `src/Models/kp.pth` | Trọng số model keypoint EfficientNet-B2 với Linear head tạo ra 28 đầu ra. |
| `src/Models/best.pt` | Checkpoint bổ sung; file này hiện không được pipeline trực tiếp tham chiếu. |

Khi gọi `predict()` mà không chỉ định `imgsz`, Ultralytics sử dụng kích thước inference mặc định là 640. Trong ball tracker, `predict()` nhận `conf=0.1`, sau đó các candidate tiếp tục được lọc bằng ngưỡng confidence `0.35`.

### Phát hiện bóng

| Metric | Kết quả |
|---|---:|
| Precision | 0.9923898891489248 |
| Recall | 1.0 |
| mAP50 | 0.995 |
| mAP50-95 | 0.5444909090909091 |

### Keypoint sân tennis

Model sử dụng EfficientNet-B2 làm backbone và Linear head để dự đoán 28 giá trị tọa độ cho 14 keypoint.

| Metric | Kết quả |
|---|---:|
| MAE | 56.7767 px |
| RMSE | 62.4694 px |
| Mean Euclidean Error | 84.2167 px |
| PCK@5 | 0.00% |
| PCK@10 | 0.00% |
| PCK@20 | 0.01% |
| Thời gian inference | 114.97 ms/image |
| FPS | 8.70 |

Các metric trên là kết quả đánh giá được ghi nhận cho từng model riêng biệt; chúng không đại diện cho độ chính xác tổng thể của toàn bộ pipeline. Thông tin về cấu hình đánh giá và phần cứng chưa được lưu trữ đầy đủ trong project. Hiện tại chưa có metric đánh giá player được ghi nhận ở đây.

## Yêu cầu

- Python 3.10 trở lên.
- Các package được liệt kê trong `requirements.txt`.
- Các checkpoint model nằm trong `src/Models/`.
- Video đầu vào có thể được OpenCV đọc.
- GPU NVIDIA/CUDA là tùy chọn; chạy trên CPU có thể chậm hơn.

## Cài đặt

Mở terminal tại thư mục gốc của project:

```powershell
python -m venv .venv
```

Kích hoạt môi trường ảo:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Cài đặt phiên bản PyTorch và Torchvision tương thích với hệ điều hành/CUDA bằng cách làm theo hướng dẫn cài đặt chính thức của PyTorch. Sau đó cài đặt các thư viện phụ thuộc của project:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu pip cài đặt phiên bản PyTorch/Torchvision không tương thích với máy, hãy cài đặt lại hai package này theo cấu hình CPU hoặc CUDA được PyTorch hỗ trợ.

## Cấu hình và chạy

1. Đặt video đầu vào cục bộ vào thư mục `Inputs/`, ví dụ: `Inputs/input_video.mp4`. Nội dung trong thư mục này không được Git theo dõi.
2. Mở `main.py` và chỉnh sửa đường dẫn input/output, đường dẫn model và stub cho phù hợp với thư mục project. Các đường dẫn mẫu hiện tại bắt đầu bằng `Personal_Project/Tennis_Analyst_Project_v2/...` và được tính tương đối từ working directory.
3. Sử dụng đường dẫn tương đối từ thư mục gốc project, ví dụ:

```python
input_video_path = "Inputs/input_video.mp4"
output_video_path = "Outputs/output_video.mp4"

player_tracker = PlayerTracker(model_path="src/Models/yolo11s.pt")
ball_tracker = BallTracker(model_path="src/Models/ball.pt")
keypoint_tracker = KeypointTracker(model_path="src/Models/kp.pth")
```

Trong các lời gọi tracker ở `main.py`, đặt đường dẫn stub trong `src/Stubs/`, ví dụ: `src/Stubs/player_stub.pt`, `src/Stubs/ball_stub.pt` và `src/Stubs/keypoint_stub.pt`.

Chạy project từ thư mục gốc:

```bash
python main.py
```

Video đầu ra được lưu theo đường dẫn `output_video_path`. Thư mục `Outputs/` không bị loại trừ bởi `.gitignore`, vì vậy bạn có thể commit video và hình ảnh kết quả lên Git.

### Stub/Cache

Trong `main.py`, các tracker được gọi với `use_stub=True`:

- Nếu stub tương thích đã tồn tại, tracker sẽ đọc dữ liệu cache thay vì chạy inference lại.
- Nếu stub chưa tồn tại, tracker sẽ chạy inference và lưu kết quả vào đường dẫn stub.
- Đặt `use_stub=False` để chạy inference mới mà không đọc hoặc ghi stub.

Khi thay đổi video, model, thông số inference hoặc logic tracking, hãy sử dụng đường dẫn stub mới hoặc đặt `use_stub=False` để tránh sử dụng cache cũ. Stub là dữ liệu pickle, không phải trọng số model. Tracker vẫn khởi tạo model từ checkpoint khi tạo đối tượng.

`batch_size` điều khiển số lượng frame được xử lý trong mỗi lần. Nếu gặp vấn đề thiếu bộ nhớ, hãy giảm giá trị này.

## Model và cache

Các checkpoint cần thiết nằm trong `src/Models/`, trong khi dữ liệu cache được lưu trong `src/Stubs/`. Repository cũng chứa mã đánh giá và một số dữ liệu huấn luyện trong `Training/`. Video/hình ảnh đầu vào dùng để chạy pipeline nên được đặt trong `Inputs/` và không nên commit lên Git.

## Cấu trúc project

```text
.
├── Inputs/                 # Media đầu vào cục bộ, bị Git bỏ qua
├── Outputs/                # Video/hình ảnh đầu ra, có thể commit
├── src/
│   ├── Constant/           # Kích thước sân tennis
│   ├── Mini_Court/         # Homography và sơ đồ sân thu nhỏ
│   ├── Models/             # Các checkpoint model
│   ├── Stubs/              # Cache tracking
│   ├── Tracker/            # Player, ball và keypoint tracker
│   └── Ultils/             # Các hàm đọc/ghi video
├── Training/               # Code huấn luyện, dữ liệu và kết quả đánh giá
├── main.py                 # Điều phối pipeline
├── requirements.txt        # Các thư viện Python phụ thuộc
└── README.md
```

Tên thư mục `Ultils` được giữ nguyên như trong source code.

## Giới hạn

- Homography dựa trên 14 keypoint của frame đầu tiên. Khi camera lia, zoom hoặc thay đổi góc quay, vị trí trên mini-court ở các frame tiếp theo có thể không chính xác.
- Việc lựa chọn player sử dụng khoảng cách pixel từ điểm chính giữa cạnh dưới bounding box đến các keypoint sân. Đây là một heuristic, không phải phương pháp ước lượng vị trí trên sân đã hiệu chỉnh phối cảnh.
- Ball interpolation tạo ra các vị trí ước lượng tại những frame không có detection trực tiếp.
- Kết quả đánh giá keypoint hiện tại cho thấy sai số trung bình cao và PCK@20 thấp; do đó, phép chiếu lên mini-court có thể bị ảnh hưởng đáng kể.
- Chất lượng tracking và annotation phụ thuộc vào video, model và dữ liệu cache được sử dụng.
- Việc đọc và ghi video theo từng frame giúp giảm số lượng frame được lưu trong bộ nhớ, nhưng dữ liệu tracking của toàn bộ video vẫn được lưu trong bộ nhớ.

## Khắc phục sự cố

| Vấn đề | Cách kiểm tra |
|---|---|
| Không tìm thấy checkpoint | Kiểm tra `model_path` có tương đối với working directory hay không; model nằm trong `src/Models/`. |
| Không mở được video | Kiểm tra `input_video_path`, codec và khả năng đọc video của OpenCV. |
| Không tìm thấy module trong `src` | Chạy `python main.py` từ thư mục gốc project để Python nhận diện package `src`. |
| Kết quả cũ xuất hiện | Thay đổi đường dẫn stub hoặc đặt `use_stub=False` để chạy inference lại. |
| Thiếu bộ nhớ | Giảm `batch_size`; thử video ngắn hơn hoặc độ phân giải thấp hơn. |
| Vị trí mini-court không chính xác | Kiểm tra keypoint ở frame đầu tiên, góc camera và homography. |

## Tài liệu tham khảo

- [Ultralytics](https://docs.ultralytics.com/)
- [OpenCV](https://docs.opencv.org/)
- [PyTorch](https://pytorch.org/get-started/locally/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Supervision](https://supervision.roboflow.com/)

