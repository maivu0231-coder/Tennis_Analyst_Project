import cv2
from src.Ultils import save_video_stream
from src.Tracker import PlayerTracker, BallTracker, KeypointTracker
from src.Mini_Court import MiniCourt

input_video_path = "Personal_Project/Tennis_Analyst_Project_v2/Inputs/input_video.mp4"
output_video_path = "Personal_Project/Tennis_Analyst_Project_v2/Outputs/output_video.mp4"

player_tracker = PlayerTracker()
ball_tracker = BallTracker()
keypoint_tracker = KeypointTracker()

player_tracks = player_tracker.get_objects_tracked_from_video(
    input_video_path,
    batch_size=20,
    use_stub=True,
    stub_path="Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/player_stub.pt",
)

keypoint_tracks = keypoint_tracker.get_objects_tracked_from_video(
    input_video_path,
    batch_size=20,
    use_stub=True,
    stub_path="Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/keypoint_stub.pt",
)

player_tracks = player_tracker.filter_player(player_tracks, keypoint_tracks)

ball_tracks = ball_tracker.get_objects_tracked_from_video(
    input_video_path,
    batch_size=20,
    use_stub=True,
    stub_path="Personal_Project/Tennis_Analyst_Project_v2/src/Stubs/ball_stub.pt",
)

ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

video_capture = cv2.VideoCapture(input_video_path)
ret, first_frame = video_capture.read()
video_capture.release()
if not ret:
    raise ValueError(f"Không thể đọc frame đầu tiên: {input_video_path}")

mini_court = MiniCourt(keypoint_tracks, first_frame)

def annotate_frame(frame, frame_index):
    frame = player_tracker.draw_frame(frame, player_tracks, frame_index)
    frame = ball_tracker.draw_frame(frame, ball_tracks, frame_index)
    frame = mini_court.draw_frame(frame, player_tracks, ball_tracks, frame_index)
    return frame

save_video_stream(input_video_path, output_video_path, annotate_frame)
