"""
==============================================================
 EXAMPLE 1 — Basic Landmark Detection
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

This is the simplest possible way to detect a landmark.
Run this file after completing the setup steps in README.md.

  python examples/basic_detection.py
"""

import sys
import os

# Make sure Python can find our src package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.landmark_detector import LandmarkDetector


def main():
    print("=" * 55)
    print("  KKR GenAI Innovations — Basic Landmark Detection")
    print("  Website : https://kkrgenaiinnovations.com")
    print("=" * 55)

    # ── OPTION A: Use Google Vision API (needs credentials) ──────────────────
    # Uncomment the block below and set your credentials path.
    #
    # detector = LandmarkDetector(
    #     backend="google_vision",
    #     credentials_path="path/to/your-key.json",
    # )
    # results = detector.detect("data/sample_images/eiffel_tower.jpg")
    # detector.print_results(results)

    # ── OPTION B: Demo mode (no credentials needed) ──────────────────────────
    # This shows you what the output looks like without any setup.

    print("\n[INFO] Running in DEMO MODE — no credentials needed.")
    print("[INFO] In real usage, replace this with your image path.\n")

    detector = LandmarkDetector(backend="local_model")
    results = detector.detect("data/sample_images/eiffel_tower.jpg")
    detector.print_results(results)

    # ── Accessing results programmatically ───────────────────────────────────
    if results:
        top = results[0]
        print(f"Top landmark   : {top['name']}")
        print(f"Confidence     : {top['confidence'] * 100:.2f}%")
        if top["latitude"]:
            print(f"GPS Location   : {top['latitude']}, {top['longitude']}")


if __name__ == "__main__":
    main()
