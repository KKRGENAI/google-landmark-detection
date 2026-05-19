"""
==============================================================
 EXAMPLE 2 — Batch Detection (multiple images at once)
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

Process many images in one go — much faster than one-by-one!

  python examples/batch_detection.py
"""

import sys
import os
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.landmark_detector import LandmarkDetector


DEMO_IMAGES = [
    "data/sample_images/eiffel_tower.jpg",
    "data/sample_images/taj_mahal.jpg",
    "data/sample_images/colosseum.jpg",
]

DEMO_RESULTS = [
    [{"name": "Eiffel Tower",    "confidence": 0.9523, "latitude": 48.8584, "longitude": 2.2945,  "description": "DEMO"}],
    [{"name": "Taj Mahal",       "confidence": 0.9871, "latitude": 27.1751, "longitude": 78.0421, "description": "DEMO"}],
    [{"name": "Colosseum",       "confidence": 0.9312, "latitude": 41.8902, "longitude": 12.4922, "description": "DEMO"}],
]


def main():
    print("=" * 60)
    print("  KKR GenAI Innovations — Batch Landmark Detection Demo")
    print("=" * 60)

    # For demo we use pre-defined results; replace with real detector below.
    # ── Real usage (uncomment after setting up credentials) ─────────────────
    # detector = LandmarkDetector(
    #     backend="google_vision",
    #     credentials_path="path/to/key.json",
    # )
    # all_results = detector.detect_batch(DEMO_IMAGES)
    # ─────────────────────────────────────────────────────────────────────────

    all_results = DEMO_RESULTS  # using demo data

    print(f"\nProcessing {len(DEMO_IMAGES)} images...\n")

    summary = []
    for img_path, results in zip(DEMO_IMAGES, all_results):
        image_name = Path(img_path).name
        if results:
            top = results[0]
            print(f"  📸 {image_name:<35} → {top['name']:<25} ({top['confidence']*100:.1f}%)")
            summary.append((image_name, top["name"], top["confidence"]))
        else:
            print(f"  📸 {image_name:<35} → No landmark detected")
            summary.append((image_name, "None", 0.0))

    print("\n" + "─" * 60)
    print(f"  Total images processed : {len(DEMO_IMAGES)}")
    detected = sum(1 for _, name, _ in summary if name != "None")
    print(f"  Landmarks detected     : {detected} / {len(DEMO_IMAGES)}")
    avg_conf = sum(c for _, _, c in summary if c > 0) / max(detected, 1)
    print(f"  Average confidence     : {avg_conf*100:.1f}%")
    print("─" * 60)


if __name__ == "__main__":
    main()
