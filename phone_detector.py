"""
Screamer — High-Precision Deep Learning Phone Detector
======================================================
This module replaces the hand-crafted computer vision heuristics with a 
deep-learning-based MediaPipe Object Detector using efficientdet_lite0.
It automatically downloads the model if it is not present.
"""

import cv2
import numpy as np
from collections import deque
import time
import urllib.request
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.absolute()
MODEL_DIR = BASE_DIR / "assets"
MODEL_PATH = MODEL_DIR / "efficientdet_lite0.tflite"

def ensure_model_downloaded():
    """Ensure the MediaPipe EfficientDet-Lite0 model is downloaded to assets."""
    if not MODEL_PATH.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        url = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite"
        print(f"Downloading MediaPipe model to {MODEL_PATH}...")
        
        # Temp file to prevent corruption in case of aborts
        temp_path = MODEL_PATH.with_suffix('.tmp')
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(temp_path, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
            
        temp_path.rename(MODEL_PATH)
        print("Model downloaded successfully.")


class PhoneDetector:
    """
    Drop-in replacement detector utilizing MediaPipe Object Detector.
    """
    def __init__(self):
        self.detector = None
        self.downloading = False
        self.download_error = None
        self._history = deque(maxlen=10)  # Frame state history (bool)
        self._state = False               # Filtered stable detection state
        
    def _init_detector(self):
        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            score_threshold=0.25,  # Sweet spot threshold to detect screen and back/case
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.ObjectDetector.create_from_options(options)

    def detect(self, frame: np.ndarray):
        """
        Runs object detection on the frame and identifies cell phones.

        Returns
        -------
        detected : bool
        display  : annotated BGR frame
        """
        h, w = frame.shape[:2]
        display = frame.copy()

        # ── Check model state and initialize ─────────────────────────────────
        if self.detector is None:
            if self.download_error:
                cv2.putText(display, f"Error: {self.download_error}", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                return False, display
            
            if not MODEL_PATH.exists():
                if not self.downloading:
                    self.downloading = True
                    # Display downloading notification
                    cv2.rectangle(display, (0, 0), (w, 52), (0, 120, 255), -1)
                    cv2.putText(display, "Downloading detection model (4.3MB)...", (12, 36),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    return False, display
                else:
                    try:
                        ensure_model_downloaded()
                        self._init_detector()
                    except Exception as e:
                        self.download_error = str(e)
                        self.downloading = False
                        cv2.putText(display, f"Download Error: {e}", (20, 100),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        return False, display
                    self.downloading = False
            else:
                try:
                    self._init_detector()
                except Exception as e:
                    self.download_error = str(e)
                    cv2.putText(display, f"Init Error: {e}", (20, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    return False, display

        # ── Inference & Parsing ──────────────────────────────────────────────
        try:
            # Ensure frame is contiguous and valid
            if frame is None or frame.size == 0:
                return False, display
                
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = self.detector.detect(mp_image)

            # ── Parse Results ────────────────────────────────────────────────
            current_phone_detected = False
            detected_boxes = []

            if detection_result and detection_result.detections:
                for detection in detection_result.detections:
                    if not detection.categories:
                        continue
                    category = detection.categories[0]
                    
                    # The COCO class is "cell phone"
                    if category.category_name and category.category_name.lower() == "cell phone":
                        bbox = detection.bounding_box
                        x1 = max(0, int(bbox.origin_x))
                        y1 = max(0, int(bbox.origin_y))
                        x2 = min(w, x1 + int(bbox.width))
                        y2 = min(h, y1 + int(bbox.height))
                        
                        # Check aspect ratio for lower-confidence detections to prevent false-positives
                        bw = x2 - x1
                        bh = y2 - y1
                        asp = bw / bh if bh > 0 else 0
                        
                        score = category.score
                        is_valid = False
                        if score >= 0.35:
                            is_valid = True
                        elif score >= 0.25:
                            # Generous aspect ratio check for low-confidence detections (portrait, landscape or rotated)
                            if 0.33 <= asp <= 3.0:
                                is_valid = True
                        
                        if is_valid:
                            current_phone_detected = True
                            detected_boxes.append((x1, y1, x2, y2, score))

            # ── Temporal Stability with Hysteresis ───────────────────────────
            self._history.append(current_phone_detected)
            
            # Stateful hysteresis logic
            recent_detections = sum(self._history)
            if not self._state:
                # Turn ON if phone is detected in >= 4 of the last 10 frames (~130ms at 30 fps)
                if recent_detections >= 4:
                    self._state = True
            else:
                # Turn OFF only if detections drop to <= 1 in the last 10 frames (~300ms of complete absence)
                if recent_detections <= 1:
                    self._state = False
                    
            phone_detected = self._state
        except Exception as e:
            cv2.putText(display, f"Error: {e}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return False, display

        # ── Bounding Box Annotation ──────────────────────────────────────────
        for (x1, y1, x2, y2, score) in detected_boxes:
            # Main boundary box (red)
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 30, 255), 3)
            # Label background
            label = f"PHONE ({int(score * 100)}%)"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(display, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 30, 255), -1)
            cv2.putText(display, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Status Banner Overlay ───────────────────────────────────────────
        if phone_detected:
            cv2.rectangle(display, (0, 0), (w, 52), (0, 0, 180), -1)
            cv2.putText(display, "PHONE DETECTED  —  PUT IT DOWN",
                        (12, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)
        else:
            cv2.rectangle(display, (0, 0), (w, 52), (0, 120, 0), -1)
            cv2.putText(display, "All Clear  |  No Phone",
                        (12, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)

        return phone_detected, display
