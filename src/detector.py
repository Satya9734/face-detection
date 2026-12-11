"""Real-time face detection module supporting Haar Cascade and MTCNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN


@dataclass
class DetectedFace:
    """Represents a detected face bounding box and aligned crop."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    face_rgb: np.ndarray  # 160x160 RGB uint8 aligned/resized crop


class FaceDetector:
    """Unified face detector with fast Haar + accurate MTCNN landmark alignment."""

    def __init__(
        self,
        backend: str = "mtcnn",
        device: str | None = None,
        min_face_size: int = 40,
        image_size: int = 160,
    ) -> None:
        self.backend = backend.lower()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.min_face_size = min_face_size

        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=14,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=self.device,
        )

        self.haar = None
        if self.backend == "haar":
            if hasattr(cv2, "CascadeClassifier"):
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.haar = cv2.CascadeClassifier(cascade_path)
            else:
                print("Warning: cv2.CascadeClassifier not available in OpenCV 5.x; falling back to MTCNN.")
                self.backend = "mtcnn"

    def _clamp_box(self, box: np.ndarray | Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        return x1, y1, x2, y2

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedFace]:
        """Detect faces in a BGR frame and return bounding boxes + 160x160 RGB crops."""
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results: List[DetectedFace] = []

        if self.backend == "haar":
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            rects = self.haar.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(self.min_face_size, self.min_face_size),
            )
            for x, y, bw, bh in rects:
                x1, y1, x2, y2 = self._clamp_box((x, y, x + bw, y + bh), w, h)
                crop = cv2.resize(frame_rgb[y1:y2, x1:x2], (self.image_size, self.image_size))
                results.append(DetectedFace(bbox=(x1, y1, x2, y2), confidence=1.0, face_rgb=crop))
            return results

        # MTCNN backend
        boxes, probs = self.mtcnn.detect(frame_rgb)
        if boxes is None or probs is None:
            return results

        for box, prob in zip(boxes, probs):
            if prob is None or prob < 0.85:
                continue
            x1, y1, x2, y2 = self._clamp_box(box, w, h)
            crop = cv2.resize(frame_rgb[y1:y2, x1:x2], (self.image_size, self.image_size))
            results.append(DetectedFace(bbox=(x1, y1, x2, y2), confidence=float(prob), face_rgb=crop))

        return results
