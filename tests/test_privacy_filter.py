import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import privacy_filter as pf  # noqa: E402


def noisy(h=200, w=200):
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("mode", ["blur", "pixelate", "mask"])
def test_only_the_box_is_changed(mode):
    orig = noisy()
    out = pf.obscure(orig.copy(), [(50, 50, 50, 50)], mode, pad=0)
    assert not np.array_equal(out[50:100, 50:100], orig[50:100, 50:100])
    out[50:100, 50:100] = orig[50:100, 50:100]
    assert np.array_equal(out, orig)


def test_boxes_at_or_beyond_edge_are_clipped():
    pf.obscure(noisy(), [(180, 180, 50, 50), (300, 300, 10, 10)], "blur")  # must not raise


def test_tampered_model_is_rejected_and_deleted(tmp_path):
    bad = tmp_path / "model.onnx"
    bad.write_bytes(b"not the real model")
    with pytest.raises(RuntimeError, match="integrity"):
        pf.load_model_bytes(bad)
    assert not bad.exists()


def test_detection_failure_fails_closed():
    class Broken:
        def setInputSize(self, size):
            pass

        def detect(self, frame):
            raise cv2.error("boom")

    frame, people = pf.process(noisy(), Broken())
    assert people is None
    assert not frame[29:].any()  # everything below the banner is blanked


def test_blank_frame_has_no_faces():
    frame, people = pf.process(np.zeros((240, 320, 3), np.uint8), pf.make_detector())
    assert people == 0
