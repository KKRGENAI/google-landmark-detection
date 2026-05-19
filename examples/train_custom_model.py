"""
==============================================================
 EXAMPLE 3 — Train Your Own Landmark Detection Model
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

This script shows you how to train a custom EfficientNetB3 model
on your own landmark images using transfer learning.

BEFORE RUNNING:
  1. Organise your images:
       data/
         Eiffel Tower/
           img001.jpg
           img002.jpg
         Taj Mahal/
           img001.jpg
           ...
  2. At least 20–50 images per landmark for decent accuracy.
  3. Run: python examples/train_custom_model.py

EXPECTED OUTPUT:
  Epoch 1/15
  32/32 ━━━━━━━━━━━━━━━━━━━━ 45s  accuracy: 0.4812 - val_accuracy: 0.5500
  Epoch 2/15
  32/32 ━━━━━━━━━━━━━━━━━━━━ 42s  accuracy: 0.6234 - val_accuracy: 0.7100
  ...
  [Phase 2 Fine-tuning]
  Epoch 16/25
  32/32 ━━━━━━━━━━━━━━━━━━━━ 55s  accuracy: 0.8901 - val_accuracy: 0.8750
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.data_preprocessing import load_dataset_from_directory
from src.model.transfer_learning import build_landmark_model, train_model
from src.utils.visualization import plot_training_history


DATA_DIR = "data/my_landmarks"       # ← change to your data folder
MODEL_SAVE_DIR = "models/"
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 10


def main():
    print("=" * 55)
    print("  KKR GenAI Innovations — Custom Model Training")
    print("  https://kkrgenaiinnovations.com")
    print("=" * 55)

    # ── Step 1: Load dataset ─────────────────────────────────────────────────
    print(f"\n[Step 1] Loading images from '{DATA_DIR}'...")
    train_ds, val_ds, test_ds, class_names = load_dataset_from_directory(DATA_DIR)
    num_classes = len(class_names)
    print(f"  Classes found: {num_classes}")
    for i, name in enumerate(class_names):
        print(f"    [{i:>3}] {name}")

    # ── Step 2: Build model ──────────────────────────────────────────────────
    print(f"\n[Step 2] Building EfficientNetB3 model ({num_classes} classes)...")
    model = build_landmark_model(num_classes=num_classes)
    model.summary()

    # ── Step 3: Train ────────────────────────────────────────────────────────
    print("\n[Step 3] Starting training...")
    hist1, hist2, trained_model = train_model(
        model,
        train_ds,
        val_ds,
        epochs_phase1=EPOCHS_PHASE1,
        epochs_phase2=EPOCHS_PHASE2,
        checkpoint_dir=MODEL_SAVE_DIR,
    )

    # ── Step 4: Evaluate ─────────────────────────────────────────────────────
    print("\n[Step 4] Evaluating on test set...")
    test_loss, test_acc, test_top5 = trained_model.evaluate(test_ds)
    print(f"  Test Accuracy  : {test_acc*100:.2f}%")
    print(f"  Top-5 Accuracy : {test_top5*100:.2f}%")
    print(f"  Test Loss      : {test_loss:.4f}")

    # ── Step 5: Plot training curves ─────────────────────────────────────────
    print("\n[Step 5] Plotting training history...")
    plot_training_history(hist1, hist2, save_path="outputs/training_history.png")
    print("  Saved to: outputs/training_history.png")

    print("\n Model training complete!")
    print(f"  Best model saved to: {MODEL_SAVE_DIR}/best_landmark_model.h5")
    print(f"  Use it: LandmarkDetector(backend='local_model', model_path='{MODEL_SAVE_DIR}/best_landmark_model.h5')")


if __name__ == "__main__":
    main()
