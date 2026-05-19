"""
==============================================================
 Transfer Learning Model — EfficientNetB3 for Landmark Detection
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

WHAT IS TRANSFER LEARNING? (for students)
─────────────────────────────────────────
Imagine you already know how to play guitar. Learning violin
becomes much easier because many skills transfer over.

Transfer learning does the same with neural networks:
  • We take a model already trained on 1.2 million images (ImageNet).
  • We "freeze" all its existing knowledge (weights).
  • We add our own final layers that specialise in LANDMARKS.
  • We train ONLY those last layers — fast, cheap, accurate!

Architecture used: EfficientNetB3
  Input Image (224×224 RGB)
       │
  EfficientNetB3 backbone  ← pre-trained, weights frozen initially
       │
  GlobalAveragePooling2D   ← compress spatial features to a vector
       │
  Dense(512, relu) + Dropout(0.4)
       │
  Dense(256, relu) + Dropout(0.3)
       │
  Dense(num_classes, softmax)  ← final probabilities per landmark
"""

import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import EfficientNetB3
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


def build_landmark_model(
    num_classes: int,
    input_shape: tuple = (224, 224, 3),
    dropout_rate: float = 0.4,
    fine_tune_layers: int = 30,
) -> "keras.Model":
    """
    Build an EfficientNetB3 transfer-learning model.

    Parameters
    ----------
    num_classes : int
        Number of landmark categories (e.g. 100).
    input_shape : tuple
        (height, width, channels) — default (224, 224, 3).
    dropout_rate : float
        Dropout percentage to reduce over-fitting.
    fine_tune_layers : int
        How many tail layers of the backbone to unfreeze for fine-tuning.

    Returns
    -------
    keras.Model — compiled and ready to train.
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

    inputs = keras.Input(shape=input_shape)

    # ── Data augmentation (applied only during training) ─────────────────────
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.10)(x)
    x = layers.RandomBrightness(0.10)(x)

    # ── EfficientNetB3 backbone ───────────────────────────────────────────────
    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    backbone.trainable = False  # freeze all weights first

    x = backbone.output
    x = layers.GlobalAveragePooling2D()(x)

    # ── Classification head ───────────────────────────────────────────────────
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.75)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="LandmarkEfficientNetB3")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")],
    )

    print(f"[Model] Built with {num_classes} classes.")
    print(f"[Model] Total params : {model.count_params():,}")
    return model


def unfreeze_for_fine_tuning(model: "keras.Model", num_layers: int = 30) -> "keras.Model":
    """
    Phase 2 — unfreeze the last `num_layers` of EfficientNetB3 backbone
    and re-compile with a much lower learning rate (fine-tuning).
    """
    backbone = model.get_layer("efficientnetb3")
    backbone.trainable = True

    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")],
    )
    print(f"[Fine-tune] Unfroze last {num_layers} layers of backbone.")
    return model


def get_training_callbacks(checkpoint_dir: str = "models/") -> list:
    """Standard callbacks for stable, efficient training."""
    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=f"{checkpoint_dir}/best_landmark_model.h5",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def train_model(
    model,
    train_ds,
    val_ds,
    epochs_phase1: int = 15,
    epochs_phase2: int = 10,
    checkpoint_dir: str = "models/",
):
    """
    Two-phase training:
      Phase 1 — backbone frozen, train only head (fast).
      Phase 2 — unfreeze last layers, fine-tune (slower, more accurate).

    Returns history objects for both phases.
    """
    callbacks = get_training_callbacks(checkpoint_dir)

    print("\n" + "="*50)
    print("  PHASE 1: Training classification head only")
    print("="*50)
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase1,
        callbacks=callbacks,
    )

    model = unfreeze_for_fine_tuning(model)

    print("\n" + "="*50)
    print("  PHASE 2: Fine-tuning backbone + head")
    print("="*50)
    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase2,
        callbacks=callbacks,
    )

    return hist1, hist2, model
