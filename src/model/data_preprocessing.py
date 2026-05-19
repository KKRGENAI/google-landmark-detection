"""
==============================================================
 Data Preprocessing — Landmark Detection
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

This module handles everything needed to get your images
ready for the model:
  ✔ Loading images from folders
  ✔ Resizing to 224×224
  ✔ Normalising pixel values (0–255 → 0.0–1.0)
  ✔ Splitting into train / validation / test sets
  ✔ Creating TensorFlow datasets with data augmentation
"""

import os
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# ── Constants ─────────────────────────────────────────────────────────────────
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE if TF_AVAILABLE else None

# Famous landmarks used as labels in the sample dataset
SAMPLE_LANDMARK_LABELS = [
    "Eiffel Tower",
    "Taj Mahal",
    "Colosseum",
    "Statue of Liberty",
    "Big Ben",
    "Great Wall of China",
    "Machu Picchu",
    "Sagrada Familia",
    "Sydney Opera House",
    "Mount Fuji",
    "Burj Khalifa",
    "Leaning Tower of Pisa",
    "Stonehenge",
    "Angkor Wat",
    "Chichen Itza",
    "Petra",
    "Alhambra",
    "Acropolis",
    "Golden Gate Bridge",
    "Empire State Building",
]


def load_image(image_path: str, target_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """
    Load a single image and normalise it.

    Returns a float32 numpy array of shape (224, 224, 3) with values in [0, 1].
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size)
    return np.array(img, dtype=np.float32) / 255.0


def load_dataset_from_directory(
    data_dir: str,
    validation_split: float = 0.2,
    test_split: float = 0.1,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
) -> Tuple:
    """
    Load images from a directory organised as:
        data_dir/
            Eiffel Tower/
                img001.jpg
                img002.jpg
            Taj Mahal/
                img001.jpg
                ...

    Returns
    -------
    (train_ds, val_ds, test_ds, class_names)
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is required. Run: pip install tensorflow")

    data_dir = Path(data_dir)
    all_image_paths = list(data_dir.rglob("*.jpg")) + list(data_dir.rglob("*.png"))
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])

    print(f"[Dataset] Found {len(all_image_paths)} images across {len(class_names)} classes.")
    print(f"[Dataset] Classes: {class_names}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(data_dir),
        validation_split=validation_split + test_split,
        subset="training",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
    )

    val_ds_full = tf.keras.utils.image_dataset_from_directory(
        str(data_dir),
        validation_split=validation_split + test_split,
        subset="validation",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
    )

    val_batches = int(len(val_ds_full) * (validation_split / (validation_split + test_split)))
    val_ds = val_ds_full.take(val_batches)
    test_ds = val_ds_full.skip(val_batches)

    # Normalise pixels to [0, 1]
    normalise = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)
    train_ds = train_ds.map(normalise, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(normalise, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(normalise, num_parallel_calls=AUTOTUNE)

    # Cache and prefetch for performance
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def preprocess_single_image(image_path: str) -> np.ndarray:
    """Prepare a single image for model inference — returns (1, 224, 224, 3)."""
    arr = load_image(image_path)
    return np.expand_dims(arr, axis=0)


def create_sample_dataset_structure(base_dir: str = "data/sample_images") -> None:
    """
    Create the expected directory structure with placeholder info files
    so students understand how to organise their own images.
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    for landmark in SAMPLE_LANDMARK_LABELS[:5]:
        landmark_dir = base / landmark
        landmark_dir.mkdir(exist_ok=True)
        readme = landmark_dir / "README.txt"
        if not readme.exists():
            readme.write_text(
                f"Place your '{landmark}' images here.\n"
                f"Supported formats: .jpg, .jpeg, .png\n"
                f"Recommended: at least 50 images for good accuracy.\n"
            )

    print(f"[Dataset] Sample structure created at '{base_dir}'")
    print("  Place your landmark images inside the corresponding folders.")
