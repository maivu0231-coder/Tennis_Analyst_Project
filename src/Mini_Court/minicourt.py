from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..Constant import (
    center_service_line,
    court_length,
    court_width,
    double_sideline_distance,
)


class MiniCourt:
    """Mini court ở góc phải video và homography từ sân thật sang mini court.

    Thứ tự 14 keypoint đầu vào:
    0..3: bốn góc sân đôi; 4..7: bốn góc sân đơn;
    8..11: giao điểm service line với sideline đơn; 12..13: giao điểm
    center service line với hai service line.
    """

    def __init__(
        self,
        court_keypoints,
        frame: np.ndarray,
        mini_width: int = 220,
        margin: int = 24,
        vertical_offset: int = 40,
        background_padding: int = 10,
        ransac_threshold: float = 5.0,
    ) -> None:
        if frame is None or frame.ndim < 2:
            raise ValueError("Cần truyền frame hợp lệ để đặt mini court")
        if mini_width <= 0:
            raise ValueError("mini_width phải lớn hơn 0")

        frame_height, frame_width = frame.shape[:2]
        self.mini_width = int(mini_width)
        self.mini_height = int(round(self.mini_width * court_length / court_width))
        self.margin = int(margin)
        self.vertical_offset = int(vertical_offset)
        self.background_padding = int(background_padding)
        self.frame_width = frame_width
        self.frame_height = frame_height

        self.start_x = frame_width - self.mini_width - self.margin
        self.start_y = self.margin + self.vertical_offset
        self.end_x = self.start_x + self.mini_width
        self.end_y = self.start_y + self.mini_height
        self.mid_x = self.start_x + self.mini_width / 2.0
        self.mid_y = self.start_y + self.mini_height / 2.0
        self.pixels_per_meter = self.mini_width / court_width

        if self.start_x < 0 or self.end_y + self.background_padding > frame_height:
            raise ValueError(
                "Frame quá nhỏ để đặt mini court kích thước 220 px ở góc phải"
            )

        self.court_keypoints = self._extract_keypoints(court_keypoints)
        self.ransac_threshold = float(ransac_threshold)
        self.homography: Optional[np.ndarray] = None
        self.inlier_mask: Optional[np.ndarray] = None
        self._conversion_cache_key = None
        self._converted_players = None
        self._converted_balls = None
        self.primary_player_ids = None
        self.calculate_homography()

    @staticmethod
    def _extract_keypoints(court_keypoints) -> np.ndarray:
        """Nhận list 14 điểm, frame tracks hoặc dict keypoints."""
        if isinstance(court_keypoints, dict):
            if "keypoints" in court_keypoints:
                court_keypoints = court_keypoints["keypoints"]
            elif "keypoint" in court_keypoints:
                frames = court_keypoints["keypoint"]
                court_keypoints = next(
                    (
                        item["keypoints"]
                        for item in frames
                        if item and item.get("keypoints") is not None
                    ),
                    None,
                )
        if court_keypoints is None:
            raise ValueError("Không tìm thấy tọa độ keypoint sân")

        points = np.asarray(court_keypoints, dtype=np.float32).reshape(-1, 2)
        if len(points) != 14:
            raise ValueError(
                f"Homography cần đúng 14 keypoint sân, nhận được {len(points)}"
            )
        return points

    def _mini_court_keypoints(self) -> np.ndarray:
        """Tọa độ đích tương ứng với thứ tự 14 keypoint của KeypointTracker."""
        left = self.start_x
        right = self.end_x
        top = self.start_y
        bottom = self.end_y
        single_margin = double_sideline_distance
        left_single = left + single_margin * self.pixels_per_meter
        right_single = right - single_margin * self.pixels_per_meter

        # center_service_line là khoảng cách từ lưới đến service line.
        service_from_baseline = court_length / 2.0 - center_service_line
        top_service = top + service_from_baseline * self.pixels_per_meter
        bottom_service = bottom - service_from_baseline * self.pixels_per_meter

        return np.asarray(
            [
                [left, top],
                [right, top],
                [left, bottom],
                [right, bottom],
                [left_single, top],
                [left_single, bottom],
                [right_single, top],
                [right_single, bottom],
                [left_single, top_service],
                [right_single, top_service],
                [left_single, bottom_service],
                [right_single, bottom_service],
                [self.mid_x, top_service],
                [self.mid_x, bottom_service],
            ],
            dtype=np.float32,
        )

    def calculate_homography(self, court_keypoints=None) -> np.ndarray:
        """Tính homography frame->mini court bằng RANSAC trên 14 điểm sân."""
        if court_keypoints is not None:
            self.court_keypoints = self._extract_keypoints(court_keypoints)

        source_points = self.court_keypoints
        target_points = self._mini_court_keypoints()
        valid = np.isfinite(source_points).all(axis=1)
        valid &= (
            (source_points[:, 0] >= 0)
            & (source_points[:, 0] < self.frame_width)
            & (source_points[:, 1] >= 0)
            & (source_points[:, 1] < self.frame_height)
        )
        if int(valid.sum()) < 4:
            raise ValueError("Cần ít nhất 4 keypoint hợp lệ để tính homography")

        matrix, inliers = cv2.findHomography(
            source_points[valid],
            target_points[valid],
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
        )
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError("RANSAC không tìm được homography hợp lệ")

        self.homography = matrix
        self.inlier_mask = inliers
        return matrix

    def transform_point_to_mini_court(self, point: Sequence[float]) -> Tuple[float, float]:
        """Chuyển điểm ảnh (x, y) thành tọa độ tương ứng trên mini court."""
        if self.homography is None:
            raise RuntimeError("Homography chưa được khởi tạo")
        if len(point) != 2 or not np.isfinite(point).all():
            raise ValueError("point phải là tọa độ hữu hạn dạng (x, y)")

        source = np.asarray(point, dtype=np.float32).reshape(1, 1, 2)
        target = cv2.perspectiveTransform(source, self.homography)[0, 0]
        return float(target[0]), float(target[1])

    def draw_mini_court(self, frame: np.ndarray) -> np.ndarray:
        """Vẽ panel xám bán trong suốt và sơ đồ sân tennis lên một frame."""
        output = frame.copy()
        pad = self.background_padding
        panel_left = max(0, self.start_x - pad)
        panel_top = max(0, self.start_y - pad)
        panel_right = min(frame.shape[1] - 1, self.end_x + pad)
        panel_bottom = min(frame.shape[0] - 1, self.end_y + pad)

        overlay = output.copy()
        cv2.rectangle(
            overlay,
            (panel_left, panel_top),
            (panel_right, panel_bottom),
            (210, 210, 210),
            thickness=-1,
        )
        cv2.addWeighted(overlay, 0.72, output, 0.28, 0, output)
        cv2.rectangle(
            output,
            (panel_left, panel_top),
            (panel_right, panel_bottom),
            (245, 245, 245),
            1,
        )

        left, right = int(self.start_x), int(self.end_x)
        top, bottom = int(self.start_y), int(self.end_y)
        mid_x, mid_y = int(round(self.mid_x)), int(round(self.mid_y))
        single_margin = int(round(double_sideline_distance * self.pixels_per_meter))
        left_single, right_single = left + single_margin, right - single_margin
        service_from_baseline = court_length / 2.0 - center_service_line
        top_service = int(round(top + service_from_baseline * self.pixels_per_meter))
        bottom_service = int(round(bottom - service_from_baseline * self.pixels_per_meter))

        court_color = (75, 105, 65)
        line_color = (245, 245, 245)
        cv2.rectangle(output, (left, top), (right, bottom), court_color, -1)
        cv2.rectangle(output, (left, top), (right, bottom), line_color, 2)
        cv2.line(output, (left, mid_y), (right, mid_y), line_color, 2)  # net
        cv2.line(output, (left_single, top), (left_single, bottom), line_color, 1)
        cv2.line(output, (right_single, top), (right_single, bottom), line_color, 1)
        cv2.line(output, (left_single, top_service), (right_single, top_service), line_color, 1)
        cv2.line(output, (left_single, bottom_service), (right_single, bottom_service), line_color, 1)
        cv2.line(output, (mid_x, top_service), (mid_x, bottom_service), line_color, 1)
        mark = 5
        cv2.line(output, (mid_x, top), (mid_x, top + mark), line_color, 1)
        cv2.line(output, (mid_x, bottom - mark), (mid_x, bottom), line_color, 1)
        return output

    @staticmethod
    def _iter_player_detections(frame_detections) -> List[dict]:
        if isinstance(frame_detections, dict):
            return [
                {**data, "id": data.get("id", track_id)}
                for track_id, data in frame_detections.items()
                if isinstance(data, dict)
            ]
        return list(frame_detections or [])

    @staticmethod
    def _iter_ball_detections(frame_detections) -> List[dict]:
        if not frame_detections:
            return []
        if isinstance(frame_detections, dict):
            return [frame_detections] if "bbox" in frame_detections else []
        return list(frame_detections)

    def convert_detections_to_mini_court(
        self,
        player_tracks: dict,
        ball_tracks: dict,
    ) -> Tuple[List[List[dict]], List[List[dict]]]:
        """Đổi vị trí player (điểm chân bbox) và ball (tâm bbox) cho mọi frame."""
        players_by_frame = player_tracks.get("player", [])
        balls_by_frame = ball_tracks.get("ball", [])
        frame_count = max(len(players_by_frame), len(balls_by_frame))

        if self.primary_player_ids is None:
            observed_ids = set()
            for frame_detections in players_by_frame:
                for detection in self._iter_player_detections(frame_detections):
                    if detection.get("id") is not None:
                        observed_ids.add(detection["id"])
            self.primary_player_ids = sorted(
                observed_ids,
                key=lambda value: int(value) if str(value).isdigit() else str(value),
            )[:2]

        players_mini: List[List[dict]] = []
        balls_mini: List[List[dict]] = []

        for frame_index in range(frame_count):
            player_frame = []
            if frame_index < len(players_by_frame):
                for detection in self._iter_player_detections(players_by_frame[frame_index]):
                    if detection.get("id") not in self.primary_player_ids:
                        continue
                    bbox = detection.get("bbox", detection.get("bboxs"))
                    if bbox is None or len(bbox) != 4:
                        continue
                    x1, y1, x2, y2 = bbox
                    point = self.transform_point_to_mini_court(((x1 + x2) / 2, y2))
                    player_frame.append({"id": detection.get("id"), "point": point})
            players_mini.append(player_frame)

            ball_frame = []
            if frame_index < len(balls_by_frame):
                for detection in self._iter_ball_detections(balls_by_frame[frame_index]):
                    if detection.get("center") is not None:
                        point = detection["center"]
                    else:
                        bbox = detection.get("bbox", detection.get("bboxs"))
                        if bbox is None or len(bbox) != 4:
                            continue
                        x1, y1, x2, y2 = bbox
                        point = ((x1 + x2) / 2, (y1 + y2) / 2)
                    ball_frame.append(
                        {"id": detection.get("id", 1), "point": self.transform_point_to_mini_court(point)}
                    )
            balls_mini.append(ball_frame)

        return players_mini, balls_mini

    # Alias dễ đọc khi gọi từ main.py.
    convert_player_and_ball_to_mini_court = convert_detections_to_mini_court

    def draw_players_and_ball_on_mini_court(
        self,
        frame: np.ndarray,
        players_mini: Sequence[dict],
        balls_mini: Sequence[dict],
    ) -> np.ndarray:
        """Vẽ player IDs và bóng lên mini court của frame hiện tại."""
        output = frame

        for player in players_mini:
            x, y = player["point"]
            frame_height, frame_width = output.shape[:2]
            # Giữ vị trí homography thực tế, kể cả khi người chơi ở ngoài baseline.
            if not (0 <= x < frame_width and 0 <= y < frame_height):
                continue
            point = (int(round(x)), int(round(y)))
            track_id = player.get("id")
            player_index = self.primary_player_ids.index(track_id)
            player_name = "A" if player_index == 0 else "B"
            color = (0, 255, 0) if player_index == 0 else (0, 165, 255)
            cv2.circle(output, point, 8, (255, 255, 255), -1)
            cv2.circle(output, point, 6, color, -1)
            label = f"{player_name} ID:{track_id}"
            (label_width, _), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2
            )
            label_x = point[0] + 9
            if label_x + label_width > frame_width - 3:
                label_x = point[0] - label_width - 9
            label_x = int(np.clip(label_x, 2, max(2, frame_width - label_width - 3)))
            label_y = int(np.clip(point[1] - 7, 16, frame_height - 4))
            cv2.putText(
                output,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

        for ball in balls_mini:
            x, y = ball["point"]
            frame_height, frame_width = output.shape[:2]
            if not (0 <= x < frame_width and 0 <= y < frame_height):
                continue
            point = (int(round(x)), int(round(y)))
            cv2.circle(output, point, 6, (0, 255, 255), -1)
            cv2.putText(
                output,
                "B",
                (point[0] + 4, point[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return output

    def draw_frame(
        self,
        frame: np.ndarray,
        player_tracks: dict,
        ball_tracks: dict,
        frame_index: int,
    ) -> np.ndarray:
        """Vẽ mini court và vị trí cầu thủ/bóng cho một frame video."""
        cache_key = (id(player_tracks), id(ball_tracks))
        if cache_key != self._conversion_cache_key:
            self._converted_players, self._converted_balls = (
                self.convert_detections_to_mini_court(player_tracks, ball_tracks)
            )
            self._conversion_cache_key = cache_key

        output = self.draw_mini_court(frame)
        if frame_index < 0 or frame_index >= len(self._converted_players):
            return output
        return self.draw_players_and_ball_on_mini_court(
            output,
            self._converted_players[frame_index],
            self._converted_balls[frame_index],
        )
