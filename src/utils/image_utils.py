"""
==============================================================
 Image Utility Functions — Landmark Detection
 KKR GenAI Innovations | https://kkrgenaiinnovations.com
==============================================================
"""

import io
import os
from pathlib import Path
from typing import Union, Tuple, Optional

import numpy as np
from PIL import Image, ImageOps, ExifTags


def load_and_validate_image(
    image_source: Union[str, bytes],
    max_size_mb: float = 10.0,
    allowed_formats: tuple = ("JPEG", "PNG", "WEBP", "BMP"),
) -> Image.Image:
    """
    Load an image from path or bytes, validate format and size.

    Raises
    ------
    ValueError  – if format or size is not acceptable.
    FileNotFoundError – if the file path does not exist.
    """
    if isinstance(image_source, bytes):
        img = Image.open(io.BytesIO(image_source))
    else:
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_source}")
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            raise ValueError(f"Image too large ({size_mb:.1f} MB). Max allowed: {max_size_mb} MB.")
        img = Image.open(path)

    img = ImageOps.exif_transpose(img)  # correct rotation from EXIF data

    if img.format and img.format not in allowed_formats:
        raise ValueError(
            f"Unsupported format '{img.format}'. Allowed: {allowed_formats}"
        )

    return img.convert("RGB")


def resize_image(
    img: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
    keep_aspect_ratio: bool = True,
) -> Image.Image:
    """
    Resize an image to target_size.
    If keep_aspect_ratio=True, pads with black to preserve the original ratio.
    """
    if keep_aspect_ratio:
        img.thumbnail(target_size, Image.LANCZOS)
        padded = Image.new("RGB", target_size, (0, 0, 0))
        offset = ((target_size[0] - img.size[0]) // 2,
                  (target_size[1] - img.size[1]) // 2)
        padded.paste(img, offset)
        return padded
    return img.resize(target_size, Image.LANCZOS)


def image_to_array(img: Image.Image, normalise: bool = True) -> np.ndarray:
    """Convert PIL Image to float32 numpy array. Normalises to [0,1] by default."""
    arr = np.array(img, dtype=np.float32)
    return arr / 255.0 if normalise else arr


def array_to_image(arr: np.ndarray) -> Image.Image:
    """Convert a numpy array back to a PIL Image."""
    if arr.max() <= 1.0:
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr.astype(np.uint8))


def download_image_from_url(url: str, save_path: Optional[str] = None) -> bytes:
    """
    Download an image from a URL and optionally save it to disk.

    Returns the raw bytes of the image.
    """
    import requests
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "")
    if "image" not in content_type:
        raise ValueError(f"URL does not point to an image (Content-Type: {content_type})")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(resp.content)
        print(f"[ImageUtils] Saved image to '{save_path}'")
    return resp.content


def get_image_info(image_path: str) -> dict:
    """Return basic metadata about an image file."""
    path = Path(image_path)
    img = Image.open(path)
    return {
        "filename": path.name,
        "format": img.format,
        "mode": img.mode,
        "width": img.width,
        "height": img.height,
        "size_kb": round(path.stat().st_size / 1024, 2),
    }
