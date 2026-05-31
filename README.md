# Brain Tumor MRI Classification with Grad-CAM

A full-stack deep learning application that classifies brain MRI scans into four categories — **glioma, meningioma, pituitary tumor, and no tumor** — using a fine-tuned ResNet18. The project pairs strong classification performance with Grad-CAM explainability and an interactive React + FastAPI web app, and includes a worked example of diagnosing and correcting a dataset shortcut that raw accuracy alone would have hidden.

![NeuroScan demo](assets/demo.gif)

*Upload an MRI, get an instant classification with a Grad-CAM heatmap showing where the model focused. React + FastAPI + PyTorch.*

<p align="center">
  <img src="assets/dashboard_demo.png" width="48%" alt="Tumor prediction with Grad-CAM" />
  &nbsp;
  <img src="assets/dashboard_notumor.png" width="48%" alt="No-tumor prediction" />
</p>

*Left: a tumor case — the Grad-CAM heatmap localizes to the tumor mass. Right: a healthy scan correctly classified as no tumor.*

---

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Diagnosing and Fixing a Dataset Shortcut](#diagnosing-and-fixing-a-dataset-shortcut)
- [How It Works](#how-it-works)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Full-Stack Demo (React + FastAPI)](#full-stack-demo-react--fastapi)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Overview

Brain tumors are commonly assessed from MRI scans, and automated classification can support triage and second-opinion workflows. This project builds an end-to-end system that:

1. Classifies an axial brain MRI slice into one of four classes.
2. Explains each prediction with a Grad-CAM heatmap, so the model's attention can be inspected rather than trusted blindly.
3. Serves the model through a polished web interface for interactive use.

A central theme of the project is **honest evaluation**. Rather than reporting a headline accuracy and stopping there, the model's attention was inspected with Grad-CAM, which surfaced a dataset shortcut in the no-tumor class. The pipeline was then revised to suppress that shortcut, and the corrected results are reported here.

---

## Results

Evaluated on the held-out **Testing set (1,600 images, never seen during training or validation)**.

| Metric | Score |
| ------ | ----- |
| Accuracy | **95.75%** |
| Macro ROC-AUC (one-vs-rest) | **0.99** |

Per-class performance:

| Class | Precision | Recall | F1 | Support |
| ----- | --------- | ------ | -- | ------- |
| Glioma | 0.994 | 0.853 | 0.918 | 400 |
| Meningioma | 0.914 | 0.988 | 0.950 | 400 |
| No tumor | 0.941 | 0.998 | 0.968 | 400 |
| Pituitary | 0.990 | 0.993 | 0.991 | 400 |

**How to read these numbers.** The four classes are balanced in the test set (400 images each), so accuracy is a fair top-line metric, but per-class precision and recall tell the fuller story. The main error mode is glioma being under-predicted (recall 0.85), most often confused with meningioma. This reflects a genuine radiological difficulty — gliomas and meningiomas can appear similar on MRI — rather than a pipeline flaw, and it persisted across model variants, which distinguishes it from artifact-driven behavior. Notably, glioma precision is 0.99: when the model predicts glioma it is almost always correct; it is simply conservative about the class.

---

## Diagnosing and Fixing a Dataset Shortcut

An initial model reached 94.7% test accuracy, but Grad-CAM revealed something the accuracy number hid: for the no-tumor class, the model's attention concentrated on **image borders, watermarks, and framing** rather than brain tissue. The no-tumor images in this dataset come from a different source than the tumor classes, with different MRI sequences, orientations, and framing — differences a model can exploit to classify by image *style* instead of *anatomy*.

To suppress this shortcut, the data pipeline was revised:

- **Per-image intensity normalization** — reduces the "different sequence brightness = different class" cue.
- **Center-cropping** — removes borders and watermarks before the image reaches the model.
- **Stronger augmentation** — random-resized cropping, rotation, and brightness/contrast jitter prevent the model from relying on framing or contrast.

After these changes the model improved to **95.75% accuracy**, and Grad-CAM confirmed that tumor-class predictions now localize to the actual tumor mass, while the no-tumor class shows a sensible diffuse pattern (no single lesion to focus on). The accuracy gain came alongside a model that is demonstrably looking at the right features — which is the entire point of including explainability.

![Grad-CAM across all four classes](assets/gradcam_grid.png)

*Grad-CAM heatmaps. Top row: input MRI per class. Bottom row: model attention. Tumor classes localize to the lesion; no-tumor shows a diffuse whole-brain scan.*

---

## How It Works

1. **Data loading** — MRI images are unified to 3 channels (for ImageNet-pretrained ResNet), resized, center-cropped, and intensity-normalized. Training data is augmented; validation and test data are kept clean.
2. **Model** — ResNet18 pretrained on ImageNet, with the final fully-connected layer replaced by a dropout layer and a new 4-class output. Transfer learning adapts strong general visual features to MRI despite limited data.
3. **Training** — AdamW optimizer with weight decay, dropout regularization, and early stopping on validation accuracy.
4. **Evaluation** — confusion matrix, per-class precision/recall/F1, and macro ROC-AUC computed on the fully held-out test set.
5. **Explainability** — Grad-CAM on the final convolutional block produces heatmaps highlighting the regions that drove each prediction.
6. **Serving** — a FastAPI backend runs inference and Grad-CAM and exposes a `/predict` endpoint; a React frontend provides the interactive UI.

### Data splitting

The dataset ships with separate `Training/` and `Testing/` folders. A **stratified validation set** is carved out of `Training/` (preserving class balance), and `Testing/` is held out entirely for the final evaluation — giving a clean train / validation / test separation.

---

## Model Architecture

- **Backbone:** ResNet18 pretrained on ImageNet (`IMAGENET1K_V1` weights)
- **Input:** 224 × 224, 3-channel (grayscale MRI expanded to 3 channels)
- **Head:** original 1000-class layer replaced with `Dropout(0.5)` → `Linear(512, 4)`
- **Loss:** cross-entropy
- **Optimizer:** AdamW with weight decay (1e-4)
- **Regularization:** dropout, weight decay, data augmentation, early stopping

Transfer learning is the key design choice: ImageNet weights already encode general visual features (edges, textures, shapes), so only ~5,600 training images are needed to adapt the network to MRI classification.

---

## Dataset

- **Source:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, masoudnickparvar — combined from figshare, SARTAJ, and Br35H)
- **Classes:** glioma, meningioma, no tumor, pituitary
- **Size:** 7,023 images total (~5,600 training, 1,600 testing); test set balanced at 400 images per class

Data is **not** committed to this repository for size and licensing reasons. Download from Kaggle and place under `dataset/` with `Training/` and `Testing/` subfolders, each containing the four class folders.

**Known limitation:** the no-tumor images originate from a different source than the tumor classes, introducing a distribution difference. The pipeline mitigates the resulting shortcut (see above), but the underlying source mismatch is inherent to the dataset. Patient-level identifiers are not available, so image-level evaluation may modestly overestimate real-world performance; patient-grouped splitting would be more rigorous.

---

## Full-Stack Demo (React + FastAPI)

An interactive web app runs the trained model end to end. The React frontend POSTs an uploaded image to the FastAPI backend, which preprocesses it with the same transforms used in training, runs inference plus Grad-CAM, and returns the prediction, per-class probabilities, and an attention heatmap as JSON.

**Architecture:**

```
React (Vite)  ──POST /predict──>  FastAPI  ──>  PyTorch ResNet18 + Grad-CAM
   frontend     (multipart image)   backend        (inference + heatmap)
       <──────────── JSON: prediction, probabilities, images ────────────
```

A Streamlit version (`src/app.py`) is also included for a quick local demo without the React frontend.

---

## Project Structure

```
brain-tumor-classification/
├── assets/                       # Grad-CAM grids, demo GIF, screenshots
├── dataset/                      # MRI data (not committed)
│   ├── Training/                 # glioma, meningioma, notumor, pituitary
│   └── Testing/                  # same four classes (held-out)
├── saved_models/                 # trained checkpoints (not committed)
├── neuroscan-frontend/           # React (Vite) frontend
│   └── src/App.jsx
├── src/
│   ├── data/
│   │   └── dataloader.py         # transforms + stratified train/val/test split
│   ├── model.py                  # ResNet18 builder
│   ├── train.py                  # training loop
│   ├── evaluate.py               # held-out test evaluation
│   ├── gradcam.py                # Grad-CAM visualizations
│   ├── api.py                    # FastAPI backend
│   └── app.py                    # Streamlit demo (alternative UI)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+ (for the React frontend)
- The Brain Tumor MRI dataset placed under `dataset/`

### 1. Clone and set up the backend

```bash
git clone https://github.com/lost-cupcake/brain-tumor-classification.git
cd brain-tumor-classification

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2. Train the model

```bash
python -m src.train
```

The data loader prints a split summary, and the best model (by validation accuracy) is saved to `saved_models/`.

### 3. Evaluate on the held-out test set

```bash
python -m src.train  # if not already trained
python -m src.evaluate
```

Prints the confusion matrix, per-class metrics, and macro ROC-AUC.

### 4. Generate Grad-CAM visualizations

```bash
python -m src.gradcam
```

Saves a Grad-CAM grid to `assets/`.

### 5. Run the full-stack app

Backend (terminal 1, from the project root):

```bash
python -m src.api          # serves on http://127.0.0.1:8000
```

Frontend (terminal 2):

```bash
cd neuroscan-frontend
npm install
npm run dev                # serves on http://localhost:5173
```

Open http://localhost:5173 and upload an MRI. Both servers must be running.

**Or** run the Streamlit version instead:

```bash
streamlit run src/app.py
```

---

## Tech Stack

| Layer | Technology |
| ----- | ---------- |
| Deep learning | PyTorch, torchvision |
| Model | ResNet18 (transfer learning) |
| Explainability | Grad-CAM |
| Metrics / splitting | scikit-learn |
| Image processing | Pillow, NumPy, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Alt. UI | Streamlit |

---

## Limitations and Next Steps

- **Glioma sensitivity (0.85).** Glioma–meningioma confusion is the dominant error; additional glioma data or a class-weighted/focal loss could improve recall.
- **Dataset source mismatch.** The no-tumor class differs in source from the tumor classes. Skull-stripping (removing all non-brain tissue) would more fully eliminate style-based cues and is the natural next step toward a publication-grade pipeline.
- **No patient-level split.** The dataset lacks patient identifiers; patient-grouped evaluation would give a stricter performance estimate.
- **2D slices.** A 3D or multi-slice approach could capture volumetric tumor structure that single-slice classification misses.
- **Deployment.** The app currently runs locally; hosting the backend (e.g. on a GPU instance) and frontend would provide a public live demo.

---

## Disclaimer

This project is for **educational and research purposes only**. It is **not** a medical device and must **not** be used for clinical diagnosis or treatment decisions.

---

## License

Released under the MIT License. See `LICENSE` for details.
