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
