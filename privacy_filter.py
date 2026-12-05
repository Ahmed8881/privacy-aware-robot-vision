"""Privacy-preserving perception for a social robot in public space.

Raw frames never leave this module: bystander faces are obscured before a frame
is shown, saved, or passed to downstream behaviour, and the only thing logged
is an aggregate count of people present (data minimisation).
"""
import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"


def load_model_bytes(path=MODEL_PATH):
    """Download YuNet once and refuse to run on a file whose hash doesn't match."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        path.unlink()
        raise RuntimeError(f"{path.name} failed integrity check; deleted. Re-run to download again.")
    return data


def make_detector(threshold=0.6):
    # loaded from memory: OpenCV can't open non-ASCII file paths on Windows
    buf = np.frombuffer(load_model_bytes(), np.uint8)
    return cv2.FaceDetectorYN.create("onnx", buf, np.empty(0, np.uint8), (320, 320), threshold)


def detect_faces(frame, detector):
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    return [] if faces is None else [tuple(int(v) for v in f[:4]) for f in faces]


def obscure(frame, boxes, mode="blur", pad=0.2):
    """Obscure each (x, y, w, h) box in place; pad grows the box to cover hair and ears."""
    H, W = frame.shape[:2]
    for x, y, w, h in boxes:
        dx, dy = int(w * pad), int(h * pad)
        x0, y0, x1, y1 = max(x - dx, 0), max(y - dy, 0), min(x + w + dx, W), min(y + h + dy, H)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = frame[y0:y1, x0:x1]
        if mode == "pixelate":
            small = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
            frame[y0:y1, x0:x1] = cv2.resize(small, roi.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        elif mode == "mask":
            frame[y0:y1, x0:x1] = 0
        else:
            k = max(roi.shape[0] // 2 * 2 + 1, 3)
            frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return frame
