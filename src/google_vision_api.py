"""
==============================================================
 Google Cloud Vision API — Landmark Detection Wrapper
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

HOW GOOGLE VISION API WORKS (for students):
─────────────────────────────────────────────
1. You take a photo of the Eiffel Tower.
2. You send that photo (as bytes) to Google's servers.
3. Google's AI model — trained on billions of images — analyses it.
4. It returns: the landmark name, confidence score, and GPS coordinates.
5. You get the result back in Python as a dictionary.

SETUP REQUIRED:
  Step 1 ── Go to https://console.cloud.google.com
  Step 2 ── Create a new project (e.g. "landmark-detection")
  Step 3 ── Enable "Cloud Vision API"
  Step 4 ── Create a Service Account > Download JSON key
  Step 5 ── Set the environment variable:
              export GOOGLE_APPLICATION_CREDENTIALS="/path/to/key.json"
            OR pass credentials_path= to the functions below.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Union

try:
    from google.cloud import vision
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False


def get_vision_client(credentials_path: Optional[str] = None):
    """
    Create and return a Google Vision API client.

    The client uses Application Default Credentials (ADC) unless
    you provide an explicit credentials_path.
    """
    if not VISION_AVAILABLE:
        raise ImportError(
            "Google Cloud Vision SDK not installed.\n"
            "Run: pip install google-cloud-vision"
        )

    if credentials_path:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(credentials_path)

    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        raise EnvironmentError(
            "\n\n  Google credentials not configured!\n"
            "  Quick fix:\n"
            "    1. Download your service account key from Google Cloud Console.\n"
            "    2. Run: export GOOGLE_APPLICATION_CREDENTIALS='/path/to/key.json'\n"
            "    OR pass credentials_path= when calling this function.\n"
        )

    return vision.ImageAnnotatorClient()


def detect_landmarks_from_file(
    image_path: str,
    credentials_path: Optional[str] = None,
    max_results: int = 10,
) -> List[Dict]:
    """
    Detect landmarks in a local image file using Google Vision API.

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the image file.
    credentials_path : str, optional
        Path to Google service account JSON key.
    max_results : int
        Maximum number of landmark annotations to return.

    Returns
    -------
    List of dicts with keys: name, confidence, latitude, longitude, bounding_box.

    Example Output
    --------------
    [
      {
        "name": "Eiffel Tower",
        "confidence": 0.9523,
        "latitude": 48.8584,
        "longitude": 2.2945,
        "bounding_box": [(0.1, 0.05), (0.9, 0.05), (0.9, 0.95), (0.1, 0.95)]
      }
    ]
    """
    client = get_vision_client(credentials_path)

    with open(image_path, "rb") as f:
        content = f.read()

    image = vision.Image(content=content)
    features = [vision.Feature(
        type_=vision.Feature.Type.LANDMARK_DETECTION,
        max_results=max_results,
    )]
    request = vision.AnnotateImageRequest(image=image, features=features)
    response = client.annotate_image(request)

    _check_errors(response)
    return _parse_landmark_response(response.landmark_annotations)


def detect_landmarks_from_url(
    image_url: str,
    credentials_path: Optional[str] = None,
    max_results: int = 10,
) -> List[Dict]:
    """
    Detect landmarks in an image referenced by a public URL.

    The URL must be publicly accessible (no login required).
    """
    client = get_vision_client(credentials_path)

    image = vision.Image(source=vision.ImageSource(image_uri=image_url))
    features = [vision.Feature(
        type_=vision.Feature.Type.LANDMARK_DETECTION,
        max_results=max_results,
    )]
    request = vision.AnnotateImageRequest(image=image, features=features)
    response = client.annotate_image(request)

    _check_errors(response)
    return _parse_landmark_response(response.landmark_annotations)


def detect_landmarks_from_bytes(
    image_bytes: bytes,
    credentials_path: Optional[str] = None,
    max_results: int = 10,
) -> List[Dict]:
    """Detect landmarks from raw image bytes."""
    client = get_vision_client(credentials_path)
    image = vision.Image(content=image_bytes)
    features = [vision.Feature(
        type_=vision.Feature.Type.LANDMARK_DETECTION,
        max_results=max_results,
    )]
    request = vision.AnnotateImageRequest(image=image, features=features)
    response = client.annotate_image(request)
    _check_errors(response)
    return _parse_landmark_response(response.landmark_annotations)


def batch_detect_landmarks(
    image_paths: List[str],
    credentials_path: Optional[str] = None,
) -> List[List[Dict]]:
    """
    Process multiple images in a single API batch call (up to 16 images).
    This is more efficient (and cheaper) than making separate API calls.
    """
    if len(image_paths) > 16:
        raise ValueError("Google Vision batch API supports at most 16 images per request.")

    client = get_vision_client(credentials_path)

    requests = []
    for path in image_paths:
        with open(path, "rb") as f:
            content = f.read()
        image = vision.Image(content=content)
        requests.append(
            vision.AnnotateImageRequest(
                image=image,
                features=[vision.Feature(
                    type_=vision.Feature.Type.LANDMARK_DETECTION,
                    max_results=5,
                )],
            )
        )

    responses = client.batch_annotate_images(requests=requests)
    return [
        _parse_landmark_response(resp.landmark_annotations)
        for resp in responses.responses
    ]


# ── Private helpers ───────────────────────────────────────────────────────────

def _check_errors(response) -> None:
    if response.error.message:
        raise RuntimeError(
            f"Google Vision API returned an error:\n  {response.error.message}\n\n"
            "Common causes:\n"
            "  • Invalid credentials / expired key\n"
            "  • Vision API not enabled on this project\n"
            "  • Billing not set up on Google Cloud Console\n"
        )


def _parse_landmark_response(annotations) -> List[Dict]:
    results = []
    for ann in annotations:
        lat, lng = None, None
        if ann.locations:
            loc = ann.locations[0].lat_lng
            lat = round(loc.latitude, 6)
            lng = round(loc.longitude, 6)

        bounding_box = [
            (round(v.x, 4), round(v.y, 4))
            for v in ann.bounding_poly.vertices
        ]

        results.append({
            "name": ann.description,
            "confidence": round(ann.score, 4),
            "latitude": lat,
            "longitude": lng,
            "bounding_box": bounding_box,
        })
    return results
