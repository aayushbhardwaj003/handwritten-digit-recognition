# Handwritten Digit Recognition Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![MNIST Accuracy](https://img.shields.io/badge/MLP%20Test%20Accuracy-99.01%25-10B981)

A full-stack deep learning web application that recognizes handwritten numbers (**1 to 6 digits**) drawn on an interactive HTML5 canvas. Powered by a **TensorFlow/Keras Multi-Layer Perceptron (MLP)** trained with handwriting data augmentation on the official **MNIST** dataset, empirically benchmarked against **Support Vector Machine (SVM)** and **K-Nearest Neighbors (KNN)** baselines, and served via a **Flask** REST API with a responsive dark-studio web UI.

---

## Key Features

- **1 to 6 Digit Recognition:** Draw single digits (`7`) or multi-digit numbers (`2026`, `987654`) left-to-right on a wide `720×240` black-and-white canvas with mouse or touchscreen support (`PointerEvents`).
- **Handwriting-Resilient MLP (99.01% Accuracy):** Trained with online spatial & stroke augmentations (rotation, shift, zoom, thickness dilation/erosion, and contrast jitter) to handle tilted, off-center, thin, or hastily written strokes.
- **Smart Digit Segmentation & Normalization:** Uses 8-connected component labeling, multi-stroke merging (keeping two-stroke `4`, `5`, and `7` intact), valley splitting for touching digits, peak contrast normalization, and center-of-mass `28×28` alignment.
- **Interactive Probability Inspection:** Displays the predicted number, average confidence, each segmented `28×28` grayscale input thumbnail, and clickable per-digit `0–9` softmax probability bar charts.
- **Empirical Benchmark Dashboard:** Compares MLP, SVM, and KNN on all 10,000 official MNIST test images with interactive metric cards, comparison charts, and hoverable `10×10` confusion matrices.
- **Built-In Validation & Controls:** Includes Draw/Erase toggle, Stroke Width slider (`8–24 px`), Undo, Clear (`C`), keyboard prediction (`Enter`), empty-canvas detection, and `> 6` digit overflow protection.

---

## Project Objective & Problem Statement

**Objective:** Automate the recognition of handwritten digits (`0–9`) and multi-digit numbers using deep neural networks, providing real-time predictions, per-digit confidence distributions, and transparent baseline comparisons.

**Problem Statement:** Manual transcription and verification of handwritten digits across paper forms, bank checks, invoices, and postal codes is slow, repetitive, and error-prone. Deep learning models trained on normalized digit datasets eliminate manual bottlenecks by classifying handwritten strokes in milliseconds.

---

## Official MNIST Dataset

This project strictly uses the **official MNIST dataset** loaded directly via `tensorflow.keras.datasets.mnist`:

| Property | Value |
| :--- | :--- |
| **Training Images** | 60,000 grayscale images |
| **Testing Images** | 10,000 grayscale images |
| **Dimensions** | 28 × 28 pixels (flattened to 784 features) |
| **Normalization** | Pixel intensities scaled from `[0, 255]` to `[0.0, 1.0]` |
| **Classes** | 10 balanced digit classes (`0` through `9`) |

---

## Implemented Algorithms

1. **MLP (Multi-Layer Perceptron) — Primary Web App Model**
   - **Architecture:** `Input(784) → Dense(768, ReLU) → BatchNorm → Dropout(0.25) → Dense(384, ReLU) → BatchNorm → Dropout(0.25) → Dense(192, ReLU) → BatchNorm → Dropout(0.20) → Dense(10, Softmax)`
   - **Augmentation & Optimization:** Online `tf.data` handwriting augmentation (random rotation `±0.055`, translation `±11%`, zoom `±14%`, morphological stroke dilation/erosion, and gamma jitter on 75% of training batches), trained with `Adam (lr=1e-3)`, `ReduceLROnPlateau`, and `EarlyStopping`.
   - **Artifact:** `models/mlp_model.keras`

2. **SVM (Support Vector Machine) — Baseline Comparison**
   - **Pipeline:** `PCA(n_components=80)` + `SVC(kernel='rbf', C=5.0, gamma='scale')` trained on all 60,000 MNIST training images.
   - **Artifact:** `models/svm_model.pkl`

3. **KNN (K-Nearest Neighbors) — Baseline Comparison**
   - **Classifier:** `KNeighborsClassifier(n_neighbors=3, weights='distance')` trained on all 60,000 MNIST training images.
   - **Artifact:** `models/knn_model.pkl`

---

## Model Evaluation Results (Official MNIST Test Set — 10,000 Images)

All metrics below are computed directly on the unmodified 10,000-image MNIST test dataset (`results/metrics.json`):

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (Primary)** | **99.01%** | **99.02%** | **99.00%** | **99.00%** | 237.77s | 0.52s |
| **SVM (PCA-80 + RBF)** | **98.62%** | **98.61%** | **98.61%** | **98.61%** | 63.56s | 14.56s |
| **KNN (k=3, distance)** | **97.17%** | **97.19%** | **97.13%** | **97.15%** | 0.05s | 7.11s |

- **MLP Messy/Distorted Stress-Test Accuracy** (rotated, shifted, and zoomed MNIST test images): **98.42%**

### Evaluation Visualizations

![MNIST Model Comparison Bar Chart](results/model_comparison.png)

![MLP Confusion Matrix Heatmap](results/confusion_matrix.png)

---

## How the Prediction Pipeline Works

1. **Canvas Capture:** The frontend sends a base64 PNG of the `720×240` drawing canvas to `POST /api/predict`.
2. **Grayscale & Polarity Normalization:** Transparent backgrounds are composited onto black; light backgrounds are automatically inverted to match MNIST (white digits on black).
3. **Digit Segmentation (1–6 Digits):** 8-connected components are extracted, disconnected strokes belonging to the same digit (e.g., two-stroke `4`, `5`, `7`) are merged, and wide touching strokes are split at narrow vertical valleys.
4. **28×28 Center-of-Mass Alignment:** Each digit is peak-contrast normalized, aspect-ratio scaled to fit a `20×20` box, gamma-adjusted for thin strokes, and center-of-mass shifted onto a `28×28` `[0, 1]` grid.
5. **Batch MLP Inference:** All segmented digits are stacked into `(N, 784)` and evaluated in a single forward pass using the preloaded Keras MLP model.

---

## Technology Stack

- **Machine Learning & Computer Vision:** Python 3.11, TensorFlow / Keras, Scikit-learn, NumPy, SciPy, Matplotlib, Pillow, Joblib
- **Backend API:** Flask
- **Frontend UI:** HTML5 Canvas, CSS3, Vanilla JavaScript (Pointer Events API)

---

## Project Structure

```text
handwritten-digit-recognition/
│
├── app.py                     # Flask backend server & REST API
├── train.py                   # MNIST training, augmentation, evaluation & plotting script
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Excludes .venv/, __pycache__/, OS artifacts
│
├── models/
│   ├── mlp_model.keras        # Saved primary TensorFlow/Keras MLP model
│   ├── svm_model.pkl          # Saved Scikit-learn SVM pipeline
│   └── knn_model.pkl          # Saved Scikit-learn KNN classifier
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py       # Multi-digit segmentation, contrast & 28x28 MNIST normalization
│   └── evaluation.py          # Classification metrics & Matplotlib chart generators
│
├── frontend/
│   ├── index.html             # Responsive dashboard & interactive UI
│   ├── style.css              # Modern dark-studio styling & responsive layout
│   └── script.js              # Drawing canvas, validation, API calls & interactive charts
│
└── results/
    ├── confusion_matrix.png   # MLP confusion matrix heatmap
    ├── model_comparison.png   # MLP vs SVM vs KNN comparison bar chart
    └── metrics.json           # Full empirical metrics & per-model confusion matrices
```

---

## Installation & Setup

> **Prerequisite:** Python `3.9–3.12` is required for TensorFlow (`Python 3.11` recommended). Pre-trained models are already included in `models/`, so you can run the app immediately after installing dependencies.

1. **Clone the repository:**

   ```bash
   git clone https://github.com/aayushbhardwaj003/handwritten-digit-recognition.git
   cd handwritten-digit-recognition
   ```

2. **Create and activate a virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* **Retrain and re-evaluate all models from scratch:**

   ```bash
   python train.py
   ```

   Downloads the official MNIST dataset, trains MLP, SVM, and KNN, evaluates them on the 10,000 test images, and regenerates `models/` and `results/`.

5. **Run the web application:**

   ```bash
   python app.py
   ```

6. **Open locally in your browser:**

   Once the Flask server is running, open `http://127.0.0.1:5000` in your browser.

---

## Using the Drawing Canvas

1. Go to the **Recognize Digit** section.
2. Draw any number containing **1 to 6 digits** from left to right using your mouse or touchscreen (leave small gaps between adjacent digits).
3. Adjust **Stroke Width** (`8–24 px`), toggle **Draw / Erase**, **Undo**, or **Clear** (`C`).
4. Click **Predict Number** (or press `Enter`) to view:
   - The **predicted number** (up to 6 digits) and **average confidence percentage**
   - Each segmented digit's **28×28 grayscale input** thumbnail and individual confidence
   - The **0–9 softmax probability distribution** for any clicked digit card
5. Empty canvases and drawings exceeding 6 digits trigger clear validation messages.

---

## REST API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the frontend application (`frontend/index.html`) |
| `/api/health` | `GET` | Returns backend status, `model_loaded`, `metrics_available`, and `max_digits` |
| `/api/metrics` | `GET` | Returns full MNIST evaluation metrics and confusion matrices from `results/metrics.json` |
| `/api/predict` | `POST` | Accepts `{"image": "data:image/png;base64,..."}` and returns segmented digit predictions |

<details>
<summary>Sample <code>POST /api/predict</code> Response</summary>

```json
{
  "predicted_number": "2026",
  "digit_count": 4,
  "confidence_percent": 99.84,
  "latency_ms": 21.4,
  "digits": [
    {
      "index": 0,
      "predicted_digit": 2,
      "confidence": 0.9991,
      "confidence_percent": 99.91,
      "probabilities": [0.0001, 0.0002, 0.9991, "..."],
      "processed_preview": "data:image/png;base64,..."
    }
  ]
}
```

</details>
