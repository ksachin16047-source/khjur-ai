import os
import subprocess
from dataclasses import dataclass
from typing import List
import cv2
from ultralytics import YOLO

MAX_DURATION_SEC = 15
MAX_CHARACTERS = 5

@dataclass
class EngineConfig:
    max_duration_sec: int = MAX_DURATION_SEC
    max_characters: int = MAX_CHARACTERS
    export_width: int = 1280
    export_height: int = 720
    fps: int = 15

class KhjurAIEngine:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self.tracker = YOLO("yolov8n.pt")

    def validate_job(self, duration_sec: float, ref_image_count: int) -> None:
        if duration_sec <= 0 or duration_sec > self.config.max_duration_sec:
            raise ValueError(f"Duration must be between 0 and {self.config.max_duration_sec}s.")
        if ref_image_count < 1 or ref_image_count > self.config.max_characters:
            raise ValueError(f"Reference images must be between 1 and {self.config.max_characters}.")

    def detect_track_frame(self, frame) -> List[int]:
        results = self.tracker.track(frame, persist=True, classes=[0], verbose=False)
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            return results[0].boxes.id.int().tolist()[: self.config.max_characters]
        return []

    def smooth_and_export_hd(self, input_video_path: str, output_video_path: str) -> str:
        vf_filter = (
            f"tmix=frames=3:weights='1 2 1',"
            f"scale={self.config.export_width}:{self.config.export_height}:flags=lanczos"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_video_path,
                "-vf", vf_filter,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                output_video_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output_video_path

from insightface.app import FaceAnalysis

def create_face_analyzer(det_size=(640, 640)):
    analyzer = FaceAnalysis(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    analyzer.prepare(ctx_id=0, det_size=det_size)
    return analyzer
