"""
==============================================================
 Unit Tests — Landmark Detector
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

Run tests with:
  python -m pytest tests/ -v

Or a single test:
  python -m pytest tests/test_detector.py::test_demo_mode -v
"""

import sys
import os
import pytest
import numpy as np
from PIL import Image
import io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.landmark_detector import LandmarkDetector
from src.utils.image_utils import (
    resize_image,
    image_to_array,
    array_to_image,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_image_bytes():
    """Create a tiny 64×64 red image as bytes for testing."""
    img = Image.new("RGB", (64, 64), color=(200, 50, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def demo_detector():
    return LandmarkDetector(backend="local_model")


# ── LandmarkDetector tests ────────────────────────────────────────────────────

class TestLandmarkDetector:

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="backend must be one of"):
            LandmarkDetector(backend="unknown_backend")

    def test_demo_mode_returns_results(self, demo_detector, sample_image_bytes):
        results = demo_detector.detect(sample_image_bytes)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_demo_result_structure(self, demo_detector, sample_image_bytes):
        results = demo_detector.detect(sample_image_bytes)
        r = results[0]
        assert "name" in r
        assert "confidence" in r
        assert "latitude" in r
        assert "longitude" in r
        assert "description" in r

    def test_confidence_threshold_filters(self, sample_image_bytes):
        detector = LandmarkDetector(backend="local_model", confidence_threshold=0.99)
        results = detector.detect(sample_image_bytes)
        for r in results:
            assert r["confidence"] >= 0.99

    def test_detect_batch_length(self, demo_detector, sample_image_bytes):
        batch = [sample_image_bytes] * 3
        all_results = demo_detector.detect_batch(batch)
        assert len(all_results) == 3

    def test_print_results_no_error(self, demo_detector, sample_image_bytes, capsys):
        results = demo_detector.detect(sample_image_bytes)
        demo_detector.print_results(results)
        out = capsys.readouterr().out
        assert "KKR GenAI Innovations" in out

    def test_print_empty_results(self, demo_detector, capsys):
        demo_detector.print_results([])
        out = capsys.readouterr().out
        assert "No landmarks" in out


# ── Image utility tests ───────────────────────────────────────────────────────

class TestImageUtils:

    def test_resize_image_correct_size(self):
        img = Image.new("RGB", (500, 300), color=(100, 150, 200))
        resized = resize_image(img, target_size=(224, 224), keep_aspect_ratio=False)
        assert resized.size == (224, 224)

    def test_resize_with_aspect_ratio(self):
        img = Image.new("RGB", (400, 200))
        resized = resize_image(img, target_size=(224, 224), keep_aspect_ratio=True)
        assert resized.size == (224, 224)

    def test_image_to_array_normalised(self):
        img = Image.new("RGB", (64, 64), color=(255, 0, 0))
        arr = image_to_array(img, normalise=True)
        assert arr.dtype == np.float32
        assert arr.max() <= 1.0
        assert arr.min() >= 0.0

    def test_image_to_array_unnormalised(self):
        img = Image.new("RGB", (64, 64), color=(128, 128, 128))
        arr = image_to_array(img, normalise=False)
        assert arr.max() > 1.0

    def test_array_to_image_roundtrip(self):
        img = Image.new("RGB", (64, 64), color=(120, 80, 200))
        arr = image_to_array(img, normalise=False)
        recovered = array_to_image(arr)
        assert recovered.size == (64, 64)


# ── Integration smoke test ────────────────────────────────────────────────────

class TestIntegration:

    def test_full_pipeline_demo(self):
        """End-to-end: create bytes → detect → check structure."""
        img = Image.new("RGB", (224, 224), color=(50, 100, 200))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        image_bytes = buf.getvalue()

        detector = LandmarkDetector(backend="local_model", confidence_threshold=0.0)
        results = detector.detect(image_bytes)

        assert isinstance(results, list)
        if results:
            assert all(isinstance(r["name"], str) for r in results)
            assert all(0.0 <= r["confidence"] <= 1.0 for r in results)
