import os
import cv2
from typing import Callable, Optional
def read_video(video_path: str) -> list:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Loi: Khong the mo video: {video_path}")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    current_frame = 0

    print(f"Bat dau doc video ({total_frames} frames)...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        current_frame += 1

        if total_frames > 0 and (current_frame % 50 == 0 or current_frame == total_frames):
            percent = (current_frame / total_frames) * 100
            print(f"\rDang doc video: {percent:.1f}% ({current_frame}/{total_frames} frames)", end="", flush=True)

    print()
    cap.release()
    return frames

def save_video(frames, output_video_path: str, fps: float = 24.0, fourcc_code: str = "mp4v")-> None:
    if frames is None:
        print("Loi: frames la None, khong the luu video!")
        return

    frames_iter = iter(frames)
    try:
        first_frame = next(frames_iter)
    except StopIteration:
        print("Loi: Danh sach frames dang trong, khong the luu video!")
        return

    height, width, _ = first_frame.shape
    total_frames = len(frames) if hasattr(frames, "__len__") else None
    #create output directory if it doesn't exist
    output_dir = os.path.dirname(output_video_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    #write first frame
    out.write(first_frame)
    idx = 1

    print("Bat dau luu video...")
    for frame in frames_iter:
        #write frame to video
        out.write(frame)
        idx += 1

        if total_frames:
            if idx % 50 == 0 or idx == total_frames:
                percent = (idx / total_frames) * 100
                print(f"\rTien do luu video: {percent:.1f}% ({idx}/{total_frames} frames)", end="", flush=True)
        else:
            if idx % 50 == 0:
                print(f"\rTien do luu video: {idx} frames da ghi...", end="", flush=True)

    if total_frames:
        print(f"\rTien do luu video: 100.0% ({idx}/{total_frames} frames)")
    else:
        print(f"\rTien do luu video: Da hoan tat {idx} frames!")

    out.release()
    print(f"Da luu video thanh cong tai: {output_video_path}")


def save_video_stream(
    video_path: str,
    output_video_path: str,
    annotate_frame: Callable,
    fps: Optional[float] = None,
    fourcc_code: str = "mp4v",
) -> str:
    """Đọc video theo luồng, annotation từng frame rồi ghi thẳng ra video mới.

    `annotate_frame(frame, frame_index)` có thể sửa frame tại chỗ hoặc trả về
    frame đã annotation. Bộ nhớ chỉ giữ frame hiện tại, không giữ cả video.
    """
    if not callable(annotate_frame):
        raise TypeError("annotate_frame phải là một hàm có thể gọi")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video đầu vào: {video_path}")

    writer = None
    frame_index = 0
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        output_fps = fps if fps and fps > 0 else (source_fps if source_fps > 0 else 24.0)
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame = annotate_frame(frame, frame_index)
            if annotated_frame is not None:
                frame = annotated_frame

            if writer is None:
                height, width = frame.shape[:2]
                output_dir = os.path.dirname(output_video_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                writer = cv2.VideoWriter(
                    output_video_path,
                    fourcc,
                    output_fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise ValueError(
                        f"Không thể tạo video đầu ra: {output_video_path}"
                    )

            writer.write(frame)
            frame_index += 1

        if frame_index == 0:
            raise ValueError(f"Video không có frame để lưu: {video_path}")

        print(f"Đã annotation và lưu {frame_index} frames: {output_video_path}")
        return output_video_path
    finally:
        cap.release()
        if writer is not None:
            writer.release()
