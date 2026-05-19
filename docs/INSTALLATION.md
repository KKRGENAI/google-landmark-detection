# Installation Guide

## KKR GenAI Innovations | https://kkrgenaiinnovations.com

---

## Quick Install

```bash
git clone https://github.com/KKRGENAI/google-landmark-detection.git
cd google-landmark-detection
python -m venv venv
source venv/bin/activate     # Mac/Linux
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

---

## Troubleshooting Common Errors

### Error: `pip install` fails with "Microsoft Visual C++"

**Solution (Windows):**
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --no-build-isolation
```

### Error: `ImportError: No module named 'cv2'`

```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-python-headless
```

### Error: TensorFlow not using GPU

1. Install CUDA 11.8 from [nvidia.com/cuda](https://developer.nvidia.com/cuda-downloads)
2. Install cuDNN 8.6 from [developer.nvidia.com/cudnn](https://developer.nvidia.com/cudnn)
3. Reinstall: `pip install tensorflow[and-cuda]`

### Error: Google credentials not found

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/key.json"  # Mac/Linux
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\key.json"           # Windows PowerShell
```

---

## Verify Installation

```bash
python -c "import tensorflow as tf; print('TF:', tf.__version__)"
python -c "from google.cloud import vision; print('Vision API: OK')"
python -c "from PIL import Image; print('Pillow: OK')"
python examples/basic_detection.py
```

---

*KKR GenAI Innovations | info@kkrgenaiinnovations.com | +1 470-861-6312*
