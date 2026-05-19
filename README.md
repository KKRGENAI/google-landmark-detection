# 🗺️ Google Landmark Detection with Machine Learning

<div align="center">

[![KKR GenAI Innovations](https://img.shields.io/badge/KKR_GenAI-Innovations-blue?style=for-the-badge)](https://kkrgenaiinnovations.com)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow?style=for-the-badge&logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange?style=for-the-badge&logo=tensorflow)](https://tensorflow.org)
[![Google Vision API](https://img.shields.io/badge/Google_Vision-API-4285F4?style=for-the-badge&logo=google)](https://cloud.google.com/vision)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Empowering Tomorrow — KKR GenAI Innovations**

*A complete, student-friendly project for detecting famous landmarks using Google Cloud Vision API and custom deep learning models.*

[🌐 Website](https://kkrgenaiinnovations.com) •
[📧 Contact](mailto:info@kkrgenaiinnovations.com) •
[💬 WhatsApp](https://wa.me/14708616312) •
[🐦 Twitter](https://x.com/kkr_genai_) •
[📘 Facebook](https://www.facebook.com/kkrgenaiinnovations) •
[📸 Instagram](https://www.instagram.com/kkrgenaiinnovations/) •
[💼 LinkedIn](https://www.linkedin.com/company/kkr-genai-innovations/about/)

</div>

---

## 📋 Table of Contents

1. [What is This Project?](#-what-is-this-project)
2. [How Does It Work?](#-how-does-it-work)
3. [Project Structure](#-project-structure)
4. [Sample Output](#-sample-output)
5. [Step-by-Step Setup Guide](#-step-by-step-setup-guide)
6. [How to Run](#-how-to-run)
7. [Train Your Own Model](#-train-your-own-model)
8. [Run the Tests](#-run-the-tests)
9. [Key Concepts for Students](#-key-concepts-for-students)
10. [About KKR GenAI Innovations](#-about-kkr-genai-innovations)

---

## 🤔 What is This Project?

This project teaches you how to build an AI system that can look at a photo and tell you **which famous landmark is in it**.

For example:
- 📸 You give it a photo → It says: **"Eiffel Tower — 95.2% confidence"**
- 📸 Another photo → **"Taj Mahal — 98.7% confidence"**
- 📸 A partial view → **"Colosseum — 63.4% confidence"** (partial = lower confidence)

### Two approaches are included:

| Approach | What it uses | Needs internet? | Needs training? |
|---|---|---|---|
| **Google Vision API** | Google's pre-trained model | ✅ Yes | ❌ No |
| **Custom ML Model** | Your own EfficientNetB3 | ❌ No | ✅ Yes |

---

## 🧠 How Does It Work?

### Approach 1: Google Cloud Vision API

```
Your Photo
    │
    ▼
[Encode as bytes]
    │
    ▼
[Send to Google's servers via API]
    │
    ▼
[Google's model analyses the image]
    │
    ▼
Result: "Eiffel Tower" — 95.2% confidence
        GPS: (48.8584, 2.2945) — Paris, France
```

### Approach 2: Custom Neural Network (EfficientNetB3)

```
Your Photo (any size)
    │
    ▼
[Resize to 224×224 pixels]
    │
    ▼
[Normalise pixels: 0–255 → 0.0–1.0]
    │
    ▼
[EfficientNetB3 Backbone]  ← pre-trained on 1.2M ImageNet images
 Detects: edges → shapes → textures → objects
    │
    ▼
[Classification Head]  ← trained only on landmark images
 Dense(512) → Dropout → Dense(256) → Dropout
    │
    ▼
[Softmax Layer]  ← converts scores to probabilities
    │
    ▼
[25 confidence scores]  — one per landmark class
    │
    ▼
Top-1: "Eiffel Tower" — 87.3%
Top-2: "Notre Dame"   —  5.2%
Top-3: "Sacre Coeur"  —  3.9%
```

---

## 📁 Project Structure

```
google-landmark-detection/
│
├── 📓 notebooks/
│   └── Landmark_Detection_Complete_Guide.ipynb  ← START HERE (students)
│
├── 🐍 src/
│   ├── landmark_detector.py        ← main detector class
│   ├── google_vision_api.py        ← Google Vision API wrapper
│   ├── model/
│   │   ├── transfer_learning.py    ← EfficientNetB3 model
│   │   └── data_preprocessing.py  ← image loading & augmentation
│   └── utils/
│       ├── visualization.py        ← charts and plots
│       └── image_utils.py          ← image loading helpers
│
├── 📊 examples/
│   ├── basic_detection.py          ← simplest example to run
│   ├── batch_detection.py          ← process many images at once
│   └── train_custom_model.py       ← train your own model
│
├── 🧪 tests/
│   └── test_detector.py            ← unit tests
│
├── 📂 data/
│   ├── landmarks_sample.csv        ← 25 landmarks with GPS coords
│   └── sample_images/              ← put your images here
│
├── 📤 outputs/
│   ├── sample_output_google_vision.txt   ← what Google API returns
│   └── sample_output_local_model.txt     ← what local model returns
│
├── 💾 models/                      ← trained model files saved here
├── requirements.txt                ← all Python packages needed
└── README.md                       ← this file
```

---

## 📊 Sample Output

### Google Vision API Output

```
=======================================================
  KKR GenAI Innovations — Landmark Detection Results
=======================================================

INPUT IMAGE : eiffel_tower.jpg

  [1] Eiffel Tower
      Confidence : 95.23%
      GPS        : (48.8584, 2.2945)
      Country    : France, Paris

  [2] Champ de Mars
      Confidence : 72.11%
      GPS        : (48.8556, 2.2986)

  [3] Seine River
      Confidence : 58.44%
      GPS        : (48.8606, 2.3376)

  Processing time : 0.84 seconds
=======================================================
```

### Custom Model Output

```
=======================================================
  Eiffel Tower Photo — Top-5 Predictions
=======================================================

  Rank  Landmark              Confidence
  ─────────────────────────────────────
   [1]  Eiffel Tower          87.34%  ✅ CORRECT
   [2]  Notre Dame             5.21%
   [3]  Sacre Coeur            3.88%
   [4]  Arc de Triomphe        2.14%
   [5]  Louvre Museum          1.43%

  Test Accuracy  : 89.40%
  Top-5 Accuracy : 98.20%
=======================================================
```

---

## 🚀 Step-by-Step Setup Guide

> **For absolute beginners — follow every step!**

### Step 1 — Install Python

1. Go to [python.org/downloads](https://python.org/downloads)
2. Download **Python 3.10 or 3.11**
3. During installation, check ✅ **"Add Python to PATH"**
4. Verify: open a terminal/command prompt and type:
   ```bash
   python --version
   ```
   You should see: `Python 3.10.x`

---

### Step 2 — Download This Project

```bash
# Option A: Clone with Git
git clone https://github.com/KKRGENAI/google-landmark-detection.git
cd google-landmark-detection

# Option B: Download ZIP
# Click the green "Code" button on GitHub → "Download ZIP" → Extract
```

---

### Step 3 — Create a Virtual Environment

A virtual environment is an **isolated Python workspace** — it keeps this project's packages separate from everything else on your computer.

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

> ✅ You'll know it's active when you see **(venv)** at the start of your terminal prompt.

---

### Step 4 — Install Required Packages

```bash
pip install -r requirements.txt
```

This installs TensorFlow, Google Vision SDK, Pillow, matplotlib, and everything else.
> ⏱️ This takes 3–10 minutes depending on your internet speed.

---

### Step 5 — (Optional) Set Up Google Vision API

> Skip this step if you just want to use the local model.

1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Create a new project (name it anything, e.g. `landmark-detection`)
3. In the search bar, type "Cloud Vision API" → click **Enable**
4. Go to **IAM & Admin** → **Service Accounts** → **Create Service Account**
5. Give it a name (e.g. `landmark-sa`) → click **Create and Continue**
6. In "Grant this service account access to project" → role: **Basic > Owner**
7. Click **Done**
8. Click on your new service account → **Keys** tab → **Add Key** → **JSON**
9. A JSON file downloads automatically — this is your **API key file**

> ⚠️ **IMPORTANT:** Never share this JSON file or commit it to Git!

10. Create a file called `.env` in the project root folder:
    ```
    GOOGLE_APPLICATION_CREDENTIALS=C:/path/to/your-key.json
    ```

---

### Step 6 — Verify Everything Works

```bash
python examples/basic_detection.py
```

**Expected output:**
```
=====================================================
  KKR GenAI Innovations — Basic Landmark Detection
=====================================================

[INFO] Running in DEMO MODE — no credentials needed.

=======================================================
  KKR GenAI Innovations — Landmark Detection Results
=======================================================

  [1] Eiffel Tower
      Confidence : 95.23%
      GPS        : (48.8584, 2.2945)
      Detail     : DEMO MODE — install model or API for real results.

=======================================================

Top landmark   : Eiffel Tower
Confidence     : 95.23%
```

---

## ▶️ How to Run

### Option A — Jupyter Notebook (Recommended for Students)

```bash
jupyter notebook notebooks/Landmark_Detection_Complete_Guide.ipynb
```

This opens an interactive guide in your browser with:
- Full explanations of every concept
- Live code you can edit and run
- Charts and visualisations
- Step-by-step examples

---

### Option B — Basic Detection (Python script)

```bash
python examples/basic_detection.py
```

---

### Option C — Batch Detection (multiple images)

```bash
python examples/batch_detection.py
```

**Expected output:**
```
============================================================
  KKR GenAI Innovations — Batch Landmark Detection Demo
============================================================

Processing 3 images...

  📸 eiffel_tower.jpg              → Eiffel Tower             (95.2%)
  📸 taj_mahal.jpg                 → Taj Mahal                (98.7%)
  📸 colosseum.jpg                 → Colosseum                (93.1%)

  ────────────────────────────────────────────────────────
  Total images processed : 3
  Landmarks detected     : 3 / 3
  Average confidence     : 95.7%
  ────────────────────────────────────────────────────────
```

---

### Option D — Use in Your Own Python Code

```python
from src.landmark_detector import LandmarkDetector

# Google Vision API (needs credentials)
detector = LandmarkDetector(
    backend='google_vision',
    credentials_path='path/to/key.json',
)
results = detector.detect('my_photo.jpg')
detector.print_results(results)

# Access results as Python objects
for result in results:
    print(f"Landmark : {result['name']}")
    print(f"Confidence: {result['confidence'] * 100:.1f}%")
    print(f"GPS      : {result['latitude']}, {result['longitude']}")
```

---

## 🏋️ Train Your Own Model

### 1. Collect Images

Organise your images in folders like this:

```
data/my_landmarks/
    Eiffel Tower/
        img001.jpg
        img002.jpg
        img003.jpg
        ... (at least 50 images recommended)
    Taj Mahal/
        img001.jpg
        ...
    Colosseum/
        ...
```

> 💡 Free image sources:
> - [Wikimedia Commons](https://commons.wikimedia.org) — open licence
> - [Unsplash](https://unsplash.com) — free high quality
> - [Google Landmarks Dataset v2](https://github.com/cvdfoundation/google-landmark)

### 2. Run Training

```bash
python examples/train_custom_model.py
```

**Expected output:**
```
==================================================
  PHASE 1: Training classification head only
==================================================
Epoch 1/15
32/32 ━━━━━━━━━━━━━━━ 45s — accuracy: 0.4812 — val_accuracy: 0.5500
Epoch 5/15
32/32 ━━━━━━━━━━━━━━━ 42s — accuracy: 0.7622 — val_accuracy: 0.7780

==================================================
  PHASE 2: Fine-tuning backbone + head
==================================================
Epoch 11/25
32/32 ━━━━━━━━━━━━━━━ 55s — accuracy: 0.8644 — val_accuracy: 0.8720
Epoch 15/25
32/32 ━━━━━━━━━━━━━━━ 54s — accuracy: 0.8933 — val_accuracy: 0.8940

✅ Best model saved!

[Step 4] Test Accuracy  : 89.40%
         Top-5 Accuracy : 98.20%
         Test Loss      : 0.3015
```

### 3. Use Your Trained Model

```python
from src.landmark_detector import LandmarkDetector

detector = LandmarkDetector(
    backend='local_model',
    model_path='models/best_landmark_model.h5',
)
results = detector.detect('my_photo.jpg')
detector.print_results(results)
```

---

## 🧪 Run the Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Expected output:
# tests/test_detector.py::TestLandmarkDetector::test_invalid_backend_raises PASSED
# tests/test_detector.py::TestLandmarkDetector::test_demo_mode_returns_results PASSED
# tests/test_detector.py::TestLandmarkDetector::test_demo_result_structure PASSED
# tests/test_detector.py::TestLandmarkDetector::test_confidence_threshold_filters PASSED
# tests/test_detector.py::TestImageUtils::test_resize_image_correct_size PASSED
# tests/test_detector.py::TestImageUtils::test_image_to_array_normalised PASSED
# tests/test_detector.py::TestIntegration::test_full_pipeline_demo PASSED
#
# =========== 9 passed in 1.23s ===========
```

---

## 📚 Key Concepts for Students

### What is a CNN (Convolutional Neural Network)?

```
Input Image (224×224)
       │
  Layer 1: Detects edges and lines
       │
  Layer 2: Combines edges into shapes
       │
  Layer 3: Combines shapes into patterns
       │
  Layer 4: Recognises objects from patterns
       │
  Output: "This is the Eiffel Tower!"
```

Think of it like your brain — when you see the Eiffel Tower, you first notice **lines**, then a **lattice pattern**, then the **tower shape**, then the full **landmark**.

---

### What is Transfer Learning?

| Without Transfer Learning | With Transfer Learning |
|---|---|
| Train from scratch | Start from pre-trained weights |
| Need 1M+ images | Need 100–500 images |
| Weeks of training | Hours of training |
| Expensive GPU time | Affordable |

We use **EfficientNetB3** pre-trained on **ImageNet** (1.2M images).  
We "freeze" all its layers and only train the final classification head.  
In Phase 2, we unfreeze the last 30 layers and fine-tune everything together.

---

### What does "Confidence" mean?

The model outputs a **probability** (0–100%) for each possible landmark.  
If it says "Eiffel Tower — 95.2%", that means the model is **very sure**.  
If it says "Taj Mahal — 63.4%", it's **somewhat sure** — maybe a partial or blurry photo.

---

### What is Data Augmentation?

Taking one image and creating many variations:
- Flip horizontally
- Rotate slightly
- Adjust brightness
- Add a bit of blur

This makes the model learn to recognise landmarks from **many angles and conditions**, not just perfect photos.

---

## 🤝 About KKR GenAI Innovations

**KKR GenAI Innovations** is a global IT solutions provider at the forefront of AI-driven innovation and digital transformation. We blend design expertise with cutting-edge technology to help businesses and learners future-proof themselves.

> *"Empowering Tomorrow — through AI-powered solutions, cutting-edge digital technologies, and training programs that prepare professionals and young learners for the opportunities of tomorrow."*

### Our Services
- 🤖 AI Solutions & Machine Learning
- 📊 Data Analytics
- 💻 Software & App Development
- ☁️ Cloud Management
- 🎓 AI Training Programs
- 📱 Digital Marketing & SEO

### Connect With Us

| Platform | Link |
|---|---|
| 🌐 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com) |
| 📧 Email | [info@kkrgenaiinnovations.com](mailto:info@kkrgenaiinnovations.com) |
| 💬 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 🐦 Twitter/X | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 Facebook | [KKR GenAI Innovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 LinkedIn | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Made with ❤️ by [KKR GenAI Innovations](https://kkrgenaiinnovations.com)**

*Empowering Tomorrow*

</div>
