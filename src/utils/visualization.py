"""
==============================================================
 Visualization Utilities — Landmark Detection
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================

Functions to display detected landmarks with bounding boxes,
confidence bars, training history charts, and map pins.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def plot_detection_results(
    image_path: str,
    results: List[Dict],
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None,
) -> None:
    """
    Display an image with detected landmark labels and confidence scores.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    results : list of dict
        Output from LandmarkDetector.detect().
    save_path : str, optional
        If given, saves the figure to disk instead of showing it.
    """
    if not MPL_AVAILABLE:
        raise ImportError("matplotlib not installed. Run: pip install matplotlib")

    img = Image.open(image_path).convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left — original image
    axes[0].imshow(img)
    axes[0].axis("off")
    axes[0].set_title("Input Image", fontsize=13, fontweight="bold")

    # Right — confidence bar chart
    if results:
        names = [r["name"] for r in results]
        scores = [r["confidence"] * 100 for r in results]
        colors = ["#2196F3" if s == max(scores) else "#90CAF9" for s in scores]

        bars = axes[1].barh(names, scores, color=colors)
        axes[1].set_xlim(0, 100)
        axes[1].set_xlabel("Confidence (%)", fontsize=11)
        axes[1].set_title("Detected Landmarks", fontsize=13, fontweight="bold")
        axes[1].invert_yaxis()

        for bar, score in zip(bars, scores):
            axes[1].text(
                bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{score:.1f}%", va="center", fontsize=10,
            )
    else:
        axes[1].text(0.5, 0.5, "No landmarks detected", ha="center", va="center")
        axes[1].axis("off")

    fig.suptitle(
        "KKR GenAI Innovations — Landmark Detection",
        fontsize=14, fontweight="bold", color="#1565C0",
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"[Visualization] Saved to '{save_path}'")
    else:
        plt.show()
    plt.close()


def plot_training_history(history1, history2=None, save_path: Optional[str] = None) -> None:
    """
    Plot accuracy and loss curves from model.fit() history objects.
    Supports both single-phase and two-phase (fine-tuning) training.
    """
    if not MPL_AVAILABLE:
        raise ImportError("matplotlib not installed.")

    def extract(h):
        return (
            h.history.get("accuracy", []),
            h.history.get("val_accuracy", []),
            h.history.get("loss", []),
            h.history.get("val_loss", []),
        )

    acc, val_acc, loss, val_loss = extract(history1)

    if history2:
        acc2, val_acc2, loss2, val_loss2 = extract(history2)
        acc += acc2
        val_acc += val_acc2
        loss += loss2
        val_loss += val_loss2
        split = len(history1.history["accuracy"])
    else:
        split = None

    epochs = range(1, len(acc) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(epochs, acc, "b-o", label="Train Accuracy", markersize=4)
    ax1.plot(epochs, val_acc, "r-s", label="Val Accuracy", markersize=4)
    if split:
        ax1.axvline(x=split, color="green", linestyle="--", label="Fine-tune start")
    ax1.set_title("Model Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, loss, "b-o", label="Train Loss", markersize=4)
    ax2.plot(epochs, val_loss, "r-s", label="Val Loss", markersize=4)
    if split:
        ax2.axvline(x=split, color="green", linestyle="--", label="Fine-tune start")
    ax2.set_title("Model Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "KKR GenAI Innovations — Training History",
        fontsize=14, fontweight="bold", color="#1565C0",
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    else:
        plt.show()
    plt.close()


def display_sample_grid(
    image_paths: List[str],
    labels: List[str],
    cols: int = 4,
    save_path: Optional[str] = None,
) -> None:
    """Display a grid of labelled sample images."""
    if not MPL_AVAILABLE:
        raise ImportError("matplotlib not installed.")

    rows = (len(image_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    axes = np.array(axes).flatten()

    for ax, path, label in zip(axes, image_paths, labels):
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.axis("off")

    for ax in axes[len(image_paths):]:
        ax.axis("off")

    fig.suptitle("Sample Landmark Images", fontsize=14, fontweight="bold", color="#1565C0")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    else:
        plt.show()
    plt.close()
