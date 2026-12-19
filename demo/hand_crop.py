"""Find the hand in an image and cut out a square around it.

MediaPipe only says where the hand is. The letter is always read by our CNN.
"""

from pathlib import Path

import cv2
import numpy as np

DETECTOR_FILE = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task")
MARGIN = 1.35  # side of the square relative to the box around the 21 hand points


class HandCropper:
    """video=True follows the hand from frame to frame, which is faster on a webcam."""

    def __init__(self, confidence=0.3, video=False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not DETECTOR_FILE.exists():
            raise FileNotFoundError(f"{DETECTOR_FILE} is missing; download it from {DETECTOR_URL}")
        self.mp, self.video, self.frame = mp, video, 0
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=DETECTOR_FILE.read_bytes()), num_hands=1,
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            min_hand_detection_confidence=confidence, min_hand_presence_confidence=confidence))

    def box(self, image_bgr):
        """(centre x, centre y, side) in pixels, or None if no hand is found.

        Tightly cropped images are tried again with a border around them, because
        the detector expects some background.
        """
        h, w = image_bgr.shape[:2]
        for border in (0,) if self.video else (0, max(h, w) // 3):
            image = image_bgr if border == 0 else cv2.copyMakeBorder(
                image_bgr, border, border, border, border, cv2.BORDER_REPLICATE)
            if max(image.shape[:2]) < 256:
                scale = 256 / max(image.shape[:2])
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            picture = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            if self.video:
                self.frame += 33  # time stamps in milliseconds must increase
                result = self.detector.detect_for_video(picture, self.frame)
            else:
                result = self.detector.detect(picture)
            if result.hand_landmarks:
                points = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
                points = points * [w + 2 * border, h + 2 * border] - border
                low, high = points.min(0), points.max(0)
                side = float((high - low).max()) * MARGIN
                if side >= 10:
                    return (*((low + high) / 2).tolist(), side)
        return None


def crop_square(image_bgr, box, size):
    """Grayscale (size, size) uint8 cut-out; areas outside the image repeat its edge."""
    cx, cy, side = box
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    side = max(int(round(side)), 2)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = max(0, -x0, -y0, x0 + side - gray.shape[1], y0 + side - gray.shape[0])
    if pad:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = gray[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
