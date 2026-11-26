import os
import pickle
from collections import deque
from typing import Dict, Optional
import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO



class PlayerTracker:
    def __init__(
        self,
        model_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Models/yolo11s.pt",
        stub_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/player_stub.pt",
    ) -> None:
        self.model_path = model_path
        self.stub_path = stub_path
        self.model = YOLO(self.model_path)
        self.tracker = sv.ByteTrack()
        self.player_labels: Dict[int, str] = {}
        self.motion_threshold = 0.025
        self.motion_pixel_threshold = 20
        self.motion_history_length = 5
        self.previous_gray = None
        self.previous_player_feet = {}
        self.player_motion_history = {}
        self.player_bbox_history = {}

    def filter_player(
        self,
        player_tracks: dict,
        keypoint_tracks: dict,
        max_players: int = 2,
    ) -> dict:
        """Giữ tối đa hai detection có điểm chân gần keypoint sân nhất mỗi frame.

        Mỗi player được đại diện bởi điểm giữa cạnh đáy bounding box. Khoảng
        cách dùng là khoảng cách Euclid nhỏ nhất đến một trong 14 keypoint sân.
        """
        if max_players <= 0:
            raise ValueError("max_players phải lớn hơn 0")

        players_by_frame = player_tracks.get("player", [])
        keypoints_by_frame = keypoint_tracks.get("keypoint", [])
        if len(keypoints_by_frame) < len(players_by_frame):
            raise ValueError(
                "keypoint_tracks phải có keypoint tương ứng cho mọi frame player"
            )

        filtered_tracks = {
            key: value for key, value in player_tracks.items() if key != "player"
        }
        filtered_tracks["player"] = []

        for frame_index, frame_players in enumerate(players_by_frame):
            frame_keypoints = keypoints_by_frame[frame_index]
            points = frame_keypoints.get("keypoints") if frame_keypoints else None
            if not frame_players or points is None:
                filtered_tracks["player"].append({})
                continue

            court_points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            court_points = court_points[np.isfinite(court_points).all(axis=1)]
            if len(court_points) == 0:
                filtered_tracks["player"].append({})
                continue

            distances = []
            for track_id, detection in frame_players.items():
                bbox = detection.get("bbox")
                if bbox is None or len(bbox) != 4:
                    continue
                x1, _, x2, y2 = bbox
                foot_point = np.asarray([(x1 + x2) / 2.0, y2], dtype=np.float32)
                nearest_distance = float(
                    np.linalg.norm(court_points - foot_point, axis=1).min()
                )
                distances.append((nearest_distance, track_id, detection))

            distances.sort(key=lambda item: item[0])
            filtered_tracks["player"].append(
                {
                    track_id: detection
                    for _, track_id, detection in distances[:max_players]
                }
            )

        return filtered_tracks

    def draw_frame(
        self,
        frame: np.ndarray,
        tracks: dict,
        frame_index: int,
    ) -> np.ndarray:
        """Vẽ bounding box, tên Player A/B và track ID lên một frame."""
        player_tracks = tracks.get("player", [])
        if frame_index < 0 or frame_index >= len(player_tracks):
            return frame

        # Sort để thứ tự gán A/B ổn định khi nhiều track xuất hiện cùng frame.
        for track_id, player_data in sorted(
            player_tracks[frame_index].items(), key=lambda item: int(item[0])
        ):
            track_id = int(track_id)
            if track_id not in self.player_labels:
                label_index = len(self.player_labels)
                if label_index == 0:
                    self.player_labels[track_id] = "Player A"
                elif label_index == 1:
                    self.player_labels[track_id] = "Player B"
                else:
                    self.player_labels[track_id] = f"Player {label_index + 1}"

            x1, y1, x2, y2 = (int(value) for value in player_data["bbox"])
            player_name = self.player_labels[track_id]
            label = f"{player_name} | ID: {track_id}"
            color = (0, 255, 0) if player_name == "Player A" else (0, 165, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text_y = max(y1 - 10, 20)
            cv2.putText(
                frame,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame

    def process_detection_to_tracks(
        self,
        results: list,
        tracks: dict,
        frame_index: int,
    ) -> None:
        for offset, result in enumerate(results):
            current_frame_index = frame_index + offset
            tracks["player"].append({})
            frame = result.orig_img
            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_difference = (
                cv2.absdiff(current_gray, self.previous_gray)
                if self.previous_gray is not None
                else None
            )
            detections = sv.Detections.from_ultralytics(result)

            if len(detections) == 0:
                self.tracker.update_with_detections(sv.Detections.empty())
                self.previous_gray = current_gray
                continue

            class_names = result.names
            person_class_ids = [
                class_id
                for class_id, class_name in class_names.items()
                if class_name == "person"
            ]
            if detections.class_id is None or not person_class_ids:
                self.tracker.update_with_detections(sv.Detections.empty())
                self.previous_gray = current_gray
                continue

            player_detections = detections[
                np.isin(detections.class_id, person_class_ids)
            ]
            if len(player_detections) == 0:
                self.tracker.update_with_detections(sv.Detections.empty())
                self.previous_gray = current_gray
                continue

            tracked_detections = self.tracker.update_with_detections(
                player_detections
            )
            # supervision 0.30.x đặt ID theo dõi trong `tracker_id`, không phải `id`.
            track_ids = getattr(tracked_detections, "tracker_id", None)
            if track_ids is None:
                track_ids = getattr(tracked_detections, "id", None)
            if track_ids is None:
                self.previous_gray = current_gray
                continue

            for bbox, class_id, track_id in zip(
                tracked_detections.xyxy,
                tracked_detections.class_id,
                track_ids,
            ):
                if (
                    track_id is None
                    or int(track_id) < 0
                    or class_names.get(int(class_id)) != "person"
                ):
                    continue

                track_id = int(track_id)
                x1, y1, x2, y2 = (int(round(value)) for value in bbox.tolist())
                height, width = current_gray.shape
                x1_clip = int(np.clip(x1, 0, width - 1))
                x2_clip = int(np.clip(x2, x1_clip + 1, width))
                y1_clip = int(np.clip(y1, 0, height - 1))
                y2_clip = int(np.clip(y2, y1_clip + 1, height))
                box_height = max(y2_clip - y1_clip, 1)

                pixel_motion = 0.0
                if frame_difference is not None:
                    roi = frame_difference[y1_clip:y2_clip, x1_clip:x2_clip]
                    if roi.size:
                        changed_pixels = roi >= self.motion_pixel_threshold
                        pixel_motion = float(np.count_nonzero(changed_pixels) / roi.size)

                foot_point = ((x1 + x2) / 2.0, float(y2))
                previous_foot = self.previous_player_feet.get(track_id)
                displacement_motion = 0.0
                if previous_foot is not None:
                    displacement = float(
                        np.linalg.norm(np.asarray(foot_point) - np.asarray(previous_foot))
                    )
                    displacement_motion = displacement / box_height
                self.previous_player_feet[track_id] = foot_point

                motion_score = max(pixel_motion, displacement_motion)
                history = self.player_motion_history.setdefault(
                    track_id, deque(maxlen=self.motion_history_length)
                )
                history.append(motion_score)
                recent_boxes = self.player_bbox_history.setdefault(
                    track_id, deque(maxlen=self.motion_history_length)
                )
                recent_boxes.append(
                    (current_frame_index, bbox.tolist(), motion_score)
                )

                # Chỉ lưu các ID có chuyển động gần đây; history giảm hiện tượng
                # bbox nhấp nháy khi cầu thủ đứng yên trong một vài frame. Khi
                # xác nhận có chuyển động, ghi bù vài frame đã chờ xác nhận.
                if max(history, default=0.0) < self.motion_threshold:
                    continue
                for past_frame_index, past_bbox, past_score in recent_boxes:
                    tracks["player"][past_frame_index][track_id] = {
                        "bbox": past_bbox,
                        "motion_score": past_score,
                    }

            self.previous_gray = current_gray

    def annotate_and_save_video(
        self,
        video_path: str,
        output_video_path: str,
        tracks: Optional[dict] = None,
        batch_size: int = 20,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
    ) -> str:
        """Track người chơi, vẽ annotation và lưu video theo luồng từng frame."""
        tracks = tracks or self.get_objects_tracked_from_video(
            video_path,
            batch_size=batch_size,
            use_stub=use_stub,
            stub_path=stub_path,
        )

        try:
            from Ultils.video_ultils import save_video_stream
        except ImportError:
            # Hỗ trợ trường hợp chạy tracker.py từ thư mục Tracker.
            from Ultils import save_video_stream 

        self.player_labels.clear()
        save_video_stream(
            video_path,
            output_video_path,
            lambda frame, index: self.draw_frame(frame, tracks, index),
        )
        return output_video_path

    def get_objects_tracked_from_video(
        self,
        video_path: str,
        batch_size: int = 20,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
    ) -> dict:
        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        stub_path = stub_path or self.stub_path
        if use_stub and os.path.exists(stub_path):
            with open(stub_path, "rb") as file:
                cached_tracks = pickle.load(file)
            if cached_tracks.get("motion_filter_version") == 2:
                return cached_tracks
            print("Stub player cũ chưa qua lọc chuyển động; đang tạo lại...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Không thể mở video: {video_path}")

        self.tracker = sv.ByteTrack()
        self.player_labels.clear()
        self.previous_gray = None
        self.previous_player_feet = {}
        self.player_motion_history = {}
        self.player_bbox_history = {}
        tracks = {"player": [], "motion_filter_version": 2}
        frame_batch = []
        frame_index = 0

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Đang xử lý video ({total_frames} frames)...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_batch.append(frame)

                if len(frame_batch) >= batch_size:
                    results = self.model.predict(
                        frame_batch,
                        conf=0.15,
                        verbose=False,
                    )
                    self.process_detection_to_tracks(results, tracks, frame_index)
                    frame_index += len(frame_batch)
                    frame_batch = []
                    if total_frames > 0:
                        progress = frame_index / total_frames * 100
                        print(
                            f"\rĐang xử lý video: {progress:.1f}% "
                            f"({frame_index}/{total_frames} frames)",
                            end="",
                            flush=True,
                        )

            if frame_batch:
                results = self.model.predict(
                    frame_batch,
                    conf=0.15,
                    verbose=False,
                )
                self.process_detection_to_tracks(results, tracks, frame_index)
                frame_index += len(frame_batch)

            if total_frames > 0:
                print(
                    f"\rĐang xử lý video: 100.0% "
                    f"({frame_index}/{total_frames} frames)"
                )

            if use_stub:
                output_dir = os.path.dirname(stub_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                with open(stub_path, "wb") as file:
                    pickle.dump(tracks, file)

            return tracks
        finally:
            cap.release()
class BallTracker:
    def __init__(
        self,
        model_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Models/ball.pt",
        stub_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/ball_stub.pt",
    ) -> None:
        self.model_path = model_path
        self.stub_path = stub_path
        self.model = YOLO(self.model_path)
        self.confidence_threshold = 0.35
        self.motion_threshold = 7.0
        self.stationary_frames_threshold = 7
        self.max_bbox_area_ratio = 0.02
        self.min_aspect_ratio = 0.5
        self.max_aspect_ratio = 2.0
        self.previous_center = None
        self.previous_gray = None
        self.stationary_frames = 0
        self.ignored_stationary_center = None

    def _get_candidates(self, result) -> list:
        """Lọc detection bóng theo confidence, kích thước và tỉ lệ bbox."""
        candidates = []
        if result.boxes is None:
            return candidates

        image = result.orig_img
        frame_height, frame_width = image.shape[:2]
        frame_area = frame_width * frame_height

        for box in result.boxes:
            confidence = float(box.conf[0].item())
            if confidence < self.confidence_threshold:
                continue

            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width == 0 or height == 0:
                continue

            area_ratio = (width * height) / frame_area
            aspect_ratio = width / height
            if (
                area_ratio > self.max_bbox_area_ratio
                or aspect_ratio < self.min_aspect_ratio
                or aspect_ratio > self.max_aspect_ratio
            ):
                continue

            candidates.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    "confidence": confidence,
                }
            )
        return candidates

    @staticmethod
    def _frame_difference_score(frame_difference: np.ndarray, bbox: list) -> float:
        """Trả về mean absolute frame difference bên trong bbox (thang 0..255)."""
        frame_height, frame_width = frame_difference.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(frame_width - 1, int(x1)))
        y1 = max(0, min(frame_height - 1, int(y1)))
        x2 = max(x1 + 1, min(frame_width, int(np.ceil(x2))))
        y2 = max(y1 + 1, min(frame_height, int(np.ceil(y2))))
        roi = frame_difference[y1:y2, x1:x2]
        return float(np.mean(roi)) if roi.size else 0.0

    def process_detection_to_tracks(
        self,
        results: list,
        tracks: dict,
        frame_index: int,
    ) -> None:
        """Lọc và chọn tối đa một quả bóng cho mỗi frame, lưu vào tracks."""
        tracks.setdefault("ball", [])

        for offset, result in enumerate(results):
            current_frame_index = frame_index + offset
            # Giữ list tracks căn chỉnh với index gốc của frame trong video.
            if current_frame_index == len(tracks["ball"]):
                tracks["ball"].append({})
            elif current_frame_index < len(tracks["ball"]):
                tracks["ball"][current_frame_index] = {}
            else:
                tracks["ball"].extend(
                    {} for _ in range(current_frame_index - len(tracks["ball"]))
                )
                tracks["ball"].append({})

            frame = result.orig_img
            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_difference = (
                cv2.absdiff(current_gray, self.previous_gray)
                if self.previous_gray is not None
                else None
            )
            candidates = self._get_candidates(result)

            selected = None
            if candidates and self.previous_center is None:
                if self.ignored_stationary_center is None:
                    # Frame đầu: lấy detection có confidence cao nhất (>= 0.35).
                    selected = max(
                        candidates, key=lambda candidate: candidate["confidence"]
                    )
                elif frame_difference is not None:
                    # Không reacquire lại chính detection đã bị xác định là đứng yên.
                    ignored_x, ignored_y = self.ignored_stationary_center
                    moving_candidates = []
                    for candidate in candidates:
                        center_x, center_y = candidate["center"]
                        distance = float(
                            np.hypot(center_x - ignored_x, center_y - ignored_y)
                        )
                        motion_score = self._frame_difference_score(
                            frame_difference, candidate["bbox"]
                        )
                        if (
                            distance >= self.motion_threshold
                            and motion_score >= self.motion_threshold
                        ):
                            candidate["distance"] = distance
                            moving_candidates.append(candidate)
                    if moving_candidates:
                        selected = min(
                            moving_candidates,
                            key=lambda candidate: candidate["distance"]
                            - candidate["confidence"] * 40.0,
                        )
                        self.ignored_stationary_center = None
                if selected is not None:
                    self.stationary_frames = 0
            elif candidates:
                previous_x, previous_y = self.previous_center
                for candidate in candidates:
                    center_x, center_y = candidate["center"]
                    candidate["distance"] = float(
                        np.hypot(center_x - previous_x, center_y - previous_y)
                    )
                    candidate["motion_score"] = (
                        self._frame_difference_score(frame_difference, candidate["bbox"])
                        if frame_difference is not None
                        else 0.0
                    )

                # Dùng frame difference xác nhận chuyển động trong ROI và khoảng
                # cách tâm để loại ứng viên đứng yên; cost ưu tiên conf cao hơn.
                moving_candidates = [
                    candidate
                    for candidate in candidates
                    if candidate["distance"] >= self.motion_threshold
                    and candidate["motion_score"] >= self.motion_threshold
                ]
                if moving_candidates:
                    selected = min(
                        moving_candidates,
                        key=lambda candidate: candidate["distance"]
                        - candidate["confidence"] * 40.0,
                    )
                    self.stationary_frames = 0
                else:
                    # Theo dõi candidate gần nhất để đếm số frame liên tiếp đứng yên.
                    nearest_candidate = min(candidates, key=lambda item: item["distance"])
                    self.previous_center = nearest_candidate["center"]
                    self.stationary_frames += 1
                    if self.stationary_frames >= self.stationary_frames_threshold:
                        self.ignored_stationary_center = nearest_candidate["center"]
                        self.previous_center = None
                        self.stationary_frames = 0

            if selected is not None:
                self.previous_center = selected["center"]
                tracks["ball"][current_frame_index] = {
                    "id": 1,
                    "bbox": selected["bbox"],
                    "center": list(selected["center"]),
                    "confidence": selected["confidence"],
                }

            self.previous_gray = current_gray

    def get_objects_tracked_from_video(
        self,
        video_path: str,
        batch_size: int = 20,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
    ) -> dict:
        """Phát hiện và track bóng xuyên suốt video, giữ index cho mọi frame."""
        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        stub_path = stub_path or self.stub_path
        if use_stub and os.path.exists(stub_path):
            with open(stub_path, "rb") as file:
                return pickle.load(file)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Không thể mở video: {video_path}")

        self.previous_center = None
        self.previous_gray = None
        self.stationary_frames = 0
        self.ignored_stationary_center = None
        tracks = {"ball": []}
        frame_batch = []
        frame_index = 0

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Đang tracking bóng ({total_frames} frames)...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_batch.append(frame)

                if len(frame_batch) >= batch_size:
                    results = self.model.predict(
                        frame_batch,
                        conf=0.1,
                        verbose=False,
                    )
                    self.process_detection_to_tracks(results, tracks, frame_index)
                    frame_index += len(frame_batch)
                    frame_batch = []

            if frame_batch:
                results = self.model.predict(
                    frame_batch,
                    conf=0.1,
                    verbose=False,
                )
                self.process_detection_to_tracks(results, tracks, frame_index)
                frame_index += len(frame_batch)

            if use_stub:
                output_dir = os.path.dirname(stub_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                with open(stub_path, "wb") as file:
                    pickle.dump(tracks, file)
            return tracks
        finally:
            cap.release()

    def draw_frame(
        self,
        frame: np.ndarray,
        tracks: dict,
        frame_index: int,
    ) -> np.ndarray:
        """Vẽ bounding box và ID của bóng lên frame."""
        ball_tracks = tracks.get("ball", [])
        if frame_index < 0 or frame_index >= len(ball_tracks):
            return frame

        ball_data = ball_tracks[frame_index]
        if not ball_data or "bbox" not in ball_data:
            return frame

        x1, y1, x2, y2 = (int(value) for value in ball_data["bbox"])
        track_id = ball_data.get("id", 1)
        color = (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"Ball | ID: {track_id}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        return frame

    def interpolate_ball_positions(self, tracks: dict) -> dict:
        """Lấp các frame khuyết bằng bbox kế tiếp theo pandas bfill."""
        ball_tracks = tracks.get("ball", [])
        rows = []
        for ball_data in ball_tracks:
            bbox = ball_data.get("bbox") if ball_data else None
            rows.append(
                {"x1": bbox[0], "y1": bbox[1], "x2": bbox[2], "y2": bbox[3]}
                if bbox is not None
                else {"x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan}
            )

        if not rows:
            return tracks

        interpolated = pd.DataFrame(rows).bfill()
        for frame_index, row in interpolated.iterrows():
            if pd.isna(row["x1"]):
                continue
            ball_tracks[frame_index] = {
                "id": 1,
                "bbox": [row["x1"], row["y1"], row["x2"], row["y2"]],
                "center": [
                    (row["x1"] + row["x2"]) / 2.0,
                    (row["y1"] + row["y2"]) / 2.0,
                ],
                "confidence": ball_tracks[frame_index].get("confidence")
                if ball_tracks[frame_index]
                else None,
            }
        return tracks

    def annotate_and_save_video(
        self,
        video_path: str,
        output_video_path: str,
        tracks: Optional[dict] = None,
        batch_size: int = 20,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
        interpolate: bool = True,
    ) -> str:
        """Annotation từng frame và lưu video theo luồng, không giữ video trong RAM."""
        if tracks is None:
            tracks = self.get_objects_tracked_from_video(
                video_path,
                batch_size=batch_size,
                use_stub=use_stub,
                stub_path=stub_path,
            )
        if interpolate:
            tracks = self.interpolate_ball_positions(tracks)

        try:
            from Ultils.video_ultils import save_video_stream
        except ImportError:
            from Ultils import save_video_stream

        save_video_stream(
            video_path,
            output_video_path,
            lambda frame, index: self.draw_frame(frame, tracks, index),
        )
        return output_video_path
class KeypointTracker:
    def __init__(
        self,
        model_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Models/kp.pth",
        stub_path: str = "Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/keypoint_stub.pt",
        input_size: int = 224,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.stub_path = stub_path
        self.input_size = input_size
        self.device_name = device
        self.model = None
        self.device = None
        self.torch = None
        self.load_model()

    def load_model(self):
        """Load checkpoint EfficientNet-B2 với head Linear trả về 28 tọa độ."""
        import torch
        from torch import nn
        from torchvision import transforms
        from torchvision.models import efficientnet_b2
        from PIL import Image

        self.torch = torch
        self.Image = Image
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self.device = torch.device(
            self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        model = efficientnet_b2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 28)

        try:
            state_dict = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:  # tương thích với bản PyTorch chưa có weights_only
            state_dict = torch.load(self.model_path, map_location=self.device)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if state_dict and all(key.startswith("module.") for key in state_dict):
            state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

        model.load_state_dict(state_dict)
        self.model = model.to(self.device).eval()
        return self.model

    def _preprocess_frame(self, frame: np.ndarray):
        """Resize và chuẩn hóa giống transform dùng khi huấn luyện checkpoint."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.Image.fromarray(rgb)
        return self.transform(image)

    def process_detection_to_track(
        self,
        predictions,
        tracks: dict,
        frame_index: int,
        frame_shapes: list,
    ) -> None:
        """Lưu 14 keypoint (28 tọa độ x/y) theo từng frame dưới tracks['keypoint']."""
        tracks.setdefault("keypoint", [])
        prediction_array = predictions.detach().cpu().numpy()

        for offset, prediction in enumerate(prediction_array):
            current_frame_index = frame_index + offset
            height, width = frame_shapes[offset]
            points = prediction.reshape(14, 2).astype(np.float32)

            # Checkpoint dùng quy ước tọa độ của training: x theo height,
            # y theo width (trong training, w/h được lấy từ img.shape ngược tên).
            points[:, 0] *= height / float(self.input_size)
            points[:, 1] *= width / float(self.input_size)
            frame_data = {"keypoints": points.tolist()}

            if current_frame_index == len(tracks["keypoint"]):
                tracks["keypoint"].append(frame_data)
            elif current_frame_index < len(tracks["keypoint"]):
                tracks["keypoint"][current_frame_index] = frame_data
            else:
                tracks["keypoint"].extend(
                    {} for _ in range(current_frame_index - len(tracks["keypoint"]))
                )
                tracks["keypoint"].append(frame_data)

    def get_track_objected_from_video(
        self,
        video_path: str,
        batch_size: int = 16,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
    ) -> dict:
        """Predict 14 keypoint cho mọi frame video, dùng batch để giảm overhead."""
        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        stub_path = stub_path or self.stub_path
        if use_stub and os.path.exists(stub_path):
            with open(stub_path, "rb") as file:
                cached_tracks = pickle.load(file)
            if cached_tracks.get("coordinate_space") == "model_224_swapped_axis_original_frame_pixels_v1":
                return cached_tracks
            print("Stub keypoint cũ không đúng hệ tọa độ; đang tạo lại...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Không thể mở video: {video_path}")

        tracks = {
            "keypoint": [],
            "coordinate_space": "model_224_swapped_axis_original_frame_pixels_v1",
        }
        frame_batch = []
        frame_shapes = []
        frame_index = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_batch.append(self._preprocess_frame(frame))
                frame_shapes.append(frame.shape[:2])

                if len(frame_batch) >= batch_size:
                    batch_tensor = self.torch.stack(frame_batch).to(self.device)
                    with self.torch.inference_mode():
                        predictions = self.model(batch_tensor)
                    self.process_detection_to_track(
                        predictions, tracks, frame_index, frame_shapes
                    )
                    frame_index += len(frame_batch)
                    frame_batch = []
                    frame_shapes = []

            if frame_batch:
                batch_tensor = self.torch.stack(frame_batch).to(self.device)
                with self.torch.inference_mode():
                    predictions = self.model(batch_tensor)
                self.process_detection_to_track(
                    predictions, tracks, frame_index, frame_shapes
                )

            if use_stub:
                output_dir = os.path.dirname(stub_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                with open(stub_path, "wb") as file:
                    pickle.dump(tracks, file)
            return tracks
        finally:
            cap.release()

    # Alias để dùng cùng tên với PlayerTracker/BallTracker.
    get_objects_tracked_from_video = get_track_objected_from_video

    def draw_frame(
        self,
        frame: np.ndarray,
        tracks: dict,
        frame_index: int,
    ) -> np.ndarray:
        """Vẽ 14 keypoint và index của chúng lên frame."""
        keypoint_tracks = tracks.get("keypoint", [])
        if frame_index < 0 or frame_index >= len(keypoint_tracks):
            return frame

        frame_data = keypoint_tracks[frame_index]
        points = frame_data.get("keypoints") if frame_data else None
        if points is None:
            return frame

        for point_index, (x, y) in enumerate(points):
            point = (int(round(x)), int(round(y)))
            height, width = frame.shape[:2]
            if not (0 <= point[0] < width and 0 <= point[1] < height):
                continue
            cv2.circle(frame, point, 5, (255, 0, 255), -1)
            cv2.putText(
                frame,
                str(point_index),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return frame

    def annotation_and_save_video(
        self,
        video_path: str,
        output_video_path: str,
        tracks: Optional[dict] = None,
        batch_size: int = 16,
        use_stub: bool = False,
        stub_path: Optional[str] = None,
    ) -> str:
        """Vẽ keypoint lên video rồi lưu từng frame theo luồng."""
        if tracks is None:
            tracks = self.get_track_objected_from_video(
                video_path,
                batch_size=batch_size,
                use_stub=use_stub,
                stub_path=stub_path,
            )

        try:
            from Ultils.video_ultils import save_video_stream
        except ImportError:
            from Ultils import save_video_stream

        save_video_stream(
            video_path,
            output_video_path,
            lambda frame, index: self.draw_frame(frame, tracks, index),
        )
        return output_video_path

    # Giữ tương thích với cách đặt tên ở hai tracker còn lại.
    annotate_and_save_video = annotation_and_save_video
