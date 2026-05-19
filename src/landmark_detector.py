"""
==============================================================
 Google Landmark Detection — Main Detector
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
 Contact : info@kkrgenaiinnovations.com | +1 470-861-6312
==============================================================

This is the core module that ties together:
  - Google Cloud Vision API  (cloud-based detection)
  - Custom CNN / Transfer-Learning model  (local detection)

HOW IT WORKS (simple explanation for students):
  1. You give it an image (file path, URL, or bytes).
  2. It sends the image to Google Vision OR runs a local model.
  3. The model recognises famous places (landmarks) in the image.
  4. It returns the name, confidence score, and GPS location.
"""

import os
import io
from pathlib import Path
from typing import Union, List, Dict, Optional

import numpy as np
from PIL import Image

# ── Optional imports (graceful degradation) ─────────────────────────────────
try:
    from google.cloud import vision
    GOOGLE_VISION_AVAILABLE = True
except ImportError:
    GOOGLE_VISION_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
# ─────────────────────────────────────────────────────────────────────────────


class LandmarkDetector:
    """
    Unified landmark detector that supports two backends:
      - 'google_vision'  : uses the Google Cloud Vision API
      - 'local_model'    : uses a locally trained CNN / EfficientNet

    Parameters
    ----------
    backend : str
        'google_vision' or 'local_model'
    credentials_path : str, optional
        Path to your Google Cloud service-account JSON file.
        Required only when backend='google_vision'.
    model_path : str, optional
        Path to a saved .h5 / SavedModel directory.
        Required only when backend='local_model'.
    confidence_threshold : float
        Minimum confidence (0–1) to report a detected landmark.
    """

    SUPPORTED_BACKENDS = ("google_vision", "local_model")

    def __init__(
        self,
        backend: str = "google_vision",
        credentials_path: Optional[str] = None,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
    ):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"backend must be one of {self.SUPPORTED_BACKENDS}, got '{backend}'"
            )

        self.backend = backend
        self.confidence_threshold = confidence_threshold
        self._client = None
        self._model = None
        self._class_labels: List[str] = []

        if backend == "google_vision":
            self._init_google_vision(credentials_path)
        else:
            self._init_local_model(model_path)

    # ── Initialisation helpers ────────────────────────────────────────────────

    def _init_google_vision(self, credentials_path: Optional[str]):
        if not GOOGLE_VISION_AVAILABLE:
            raise ImportError(
                "google-cloud-vision is not installed.\n"
                "Run: pip install google-cloud-vision"
            )
        if credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(credentials_path)
        elif not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            raise EnvironmentError(
                "Google credentials not found.\n"
                "Either pass credentials_path= or set the environment variable:\n"
                "  GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json"
            )
        self._client = vision.ImageAnnotatorClient()
        print("[LandmarkDetector] Google Vision client initialised successfully.")

    def _init_local_model(self, model_path: Optional[str]):
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is not installed.\n"
                "Run: pip install tensorflow"
            )
        if model_path and Path(model_path).exists():
            self._model = tf.keras.models.load_model(model_path)
            print(f"[LandmarkDetector] Loaded local model from '{model_path}'.")
        else:
            print("[LandmarkDetector] No model path provided — using demo mode.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image_source: Union[str, bytes, Path]) -> List[Dict]:
        """
        Detect landmarks in an image.

        Parameters
        ----------
        image_source : str | bytes | Path
            - File path  : '/home/user/eiffel.jpg'
            - URL string : 'https://example.com/taj_mahal.jpg'
            - Raw bytes  : open('img.jpg','rb').read()

        Returns
        -------
        list of dict
            Each dict has keys:
              'name'        – landmark name (str)
              'confidence'  – score 0–1 (float)
              'latitude'    – GPS lat (float | None)
              'longitude'   – GPS lng (float | None)
              'description' – extra detail (str)

        Example
        -------
        >>> detector = LandmarkDetector(backend='google_vision',
        ...                             credentials_path='key.json')
        >>> results = detector.detect('eiffel_tower.jpg')
        >>> for r in results:
        ...     print(r['name'], r['confidence'])
        Eiffel Tower  0.9523
        """
        image_bytes = self._load_image_bytes(image_source)

        if self.backend == "google_vision":
            raw = self._detect_google_vision(image_bytes)
        else:
            raw = self._detect_local_model(image_bytes)

        return [r for r in raw if r["confidence"] >= self.confidence_threshold]

    def detect_batch(self, image_sources: List[Union[str, bytes, Path]]) -> List[List[Dict]]:
        """Run detect() on a list of images and return a list of result lists."""
        return [self.detect(src) for src in image_sources]

    # ── Backend implementations ───────────────────────────────────────────────

    def _detect_google_vision(self, image_bytes: bytes) -> List[Dict]:
        image = vision.Image(content=image_bytes)
        response = self._client.landmark_detection(image=image)

        if response.error.message:
            raise RuntimeError(
                f"Google Vision API error: {response.error.message}"
            )

        results = []
        for landmark in response.landmark_annotations:
            lat, lng = None, None
            if landmark.locations:
                loc = landmark.locations[0].lat_lng
                lat, lng = loc.latitude, loc.longitude

            results.append(
                {
                    "name": landmark.description,
                    "confidence": round(landmark.score, 4),
                    "latitude": lat,
                    "longitude": lng,
                    "description": f"Detected via Google Vision API. "
                                   f"Mid-point bounding poly: "
                                   f"{[(v.x, v.y) for v in landmark.bounding_poly.vertices]}",
                }
            )
        return results

    def _detect_local_model(self, image_bytes: bytes) -> List[Dict]:
        if self._model is None:
            return self._demo_response()

        img_array = self._preprocess_image(image_bytes)
        predictions = self._model.predict(img_array, verbose=0)[0]
        top_k_idx = np.argsort(predictions)[::-1][:5]

        results = []
        for idx in top_k_idx:
            label = self._class_labels[idx] if self._class_labels else f"Landmark_{idx}"
            results.append(
                {
                    "name": label,
                    "confidence": round(float(predictions[idx]), 4),
                    "latitude": None,
                    "longitude": None,
                    "description": "Detected via local EfficientNet model.",
                }
            )
        return results

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load_image_bytes(source: Union[str, bytes, Path]) -> bytes:
        if isinstance(source, bytes):
            return source
        source = str(source)
        if source.startswith("http://") or source.startswith("https://"):
            import requests
            resp = requests.get(source, timeout=10)
            resp.raise_for_status()
            return resp.content
        with open(source, "rb") as f:
            return f.read()

    @staticmethod
    def _preprocess_image(image_bytes: bytes, target_size=(224, 224)) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(target_size)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _demo_response() -> List[Dict]:
        """Returns synthetic results when no real model/API is available."""
        return [
            {
                "name": "Eiffel Tower",
                "confidence": 0.9523,
                "latitude": 48.8584,
                "longitude": 2.2945,
                "description": "DEMO MODE — install model or API for real results.",
            }
        ]

    # ── Pretty print ─────────────────────────────────────────────────────────

    def print_results(self, results: List[Dict]) -> None:
        if not results:
            print("No landmarks detected above the confidence threshold.")
            return
        print(f"\n{'='*55}")
        print(f"  KKR GenAI Innovations — Landmark Detection Results")
        print(f"{'='*55}")
        for i, r in enumerate(results, 1):
            print(f"\n  [{i}] {r['name']}")
            print(f"      Confidence : {r['confidence']*100:.2f}%")
            if r["latitude"] is not None:
                print(f"      GPS        : ({r['latitude']:.4f}, {r['longitude']:.4f})")
            print(f"      Detail     : {r['description']}")
        print(f"\n{'='*55}\n")
