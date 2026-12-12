# DR-Defer

**An Uncertainty-Aware and Explainable EfficientNet Ensemble Framework for Reliable Diabetic Retinopathy Grading**

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/ujwalreddy18/dr-defer)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-Uvicorn-009688)
![Status](https://img.shields.io/badge/Status-research%20prototype-lightgrey)

**Try it now: https://huggingface.co/spaces/ujwalreddy18/dr-defer**

> **Research use only. Not a medical device.** DR-Defer grades the severity of diabetic retinopathy in patients who already have diabetes. It does not detect diabetes, and it must not be used to make clinical decisions.

Capstone project, Team 219, School of Computer Science and AI, SR University, Warangal.

**Contents:** [Overview](#overview) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [API](#api) · [Settings](#settings) · [Repository structure](#repository-structure) · [Privacy](#privacy-and-data) · [Team](#team)

---

## Overview

Diabetic retinopathy (DR) damages the blood vessels of the retina. It is graded on five stages from a retinal (fundus) photograph:

| Stage | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Name | No DR | Mild | Moderate | Severe | Proliferative |

Most classifiers always give an answer, even for an image they cannot read. DR-Defer is built to know when it is unsure.

| Feature | What it does |
|---|---|
| **Ensemble** | Three EfficientNet-B0 networks (seeds 0, 1, 2) vote on the stage. |
| **Calibration** | Temperature scaling makes the stated confidence close to the real chance of being right. |
| **Deferral** | When confidence is below 0.4987, the case goes to a human specialist and no grade is given. |
| **Explainability** | A Grad-CAM heat map shows where the models looked. |
| **Input check** | The app warns when an upload does not look like a retinal photograph. |

## How it works

```mermaid
flowchart TD
    A["Retinal photo"] --> B["Pre-process: crop black border, pad to square,<br/>resize to 512 px, JPEG q92, ImageNet normalise"]
    B --> C["3 x EfficientNet-B0<br/>(seeds 0, 1, 2)"]
    C --> D["Per-model temperature scaling,<br/>then average"]
    D --> E["Ensemble temperature TE"]
    E --> F{"Confidence >= 0.4987 ?"}
    F -- Yes --> G["Report stage 0 to 4<br/>+ Grad-CAM heat map"]
    F -- No --> H["Defer to a specialist<br/>(no grade)"]
```

- **Backbone:** EfficientNet-B0 (`timm`), ImageNet weights, 5-way output, about 16 MB per model.
- **Training:** 512 px input, AdamW, one-cycle schedule, 15 epochs, class-weighted loss, on a Kaggle GPU.
- **Deferral threshold:** `TAU = 0.5013` (defer when `1 - confidence > TAU`). It was chosen on the validation set only, so that 80% of validation cases are graded.

## Results

**EyePACS test set** (2,166 images, split by patient)

| Metric | Value |
|---|---|
| Accuracy | 0.666 |
| Quadratic weighted kappa (QWK) | 0.749 |
| Macro F1 | 0.595 |
| Expected calibration error (ECE) | 0.033 |
| Referable DR (stage 2+): AUC | 0.925 |
| Referable DR: sensitivity / specificity | 78.0% / 90.2% |

**With deferral:** 80.5% of cases are graded automatically at accuracy 0.726 and QWK 0.815. The other 19.5% go to a specialist.

**External test on APTOS 2019** (3,662 images, never used for training or tuning): accuracy 0.642, QWK 0.863, ECE 0.091, 92.3% graded automatically. The threshold does not transfer unchanged to a new dataset, so a new site needs its own calibration.

**Known limits**
- Macro F1 (0.595) shows the rarer stages are weaker than the common ones.
- Sensitivity for referable DR is 78%, which is not enough for screening.
- Training used a subset of one main dataset, and there is no clinical validation.

## Quick start

Requires Python 3. The three weight files are already in this repository.

```bash
git clone https://github.com/ujwalreddy18/dr-defer.git
cd dr-defer

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python server.py
```

Your browser opens http://127.0.0.1:8000 by itself. Upload a retinal photograph to see the grade, the confidence, the stage probabilities and the heat map, or a deferral message. Stop the server with `Ctrl+C`.

It runs on CPU, and uses a GPU automatically when one is present.

## API

`POST /api/predict` with a multipart form field named `file` (an image, up to 20 MB).

```bash
curl -F "file=@retina.jpg" http://127.0.0.1:8000/api/predict
```

<details>
<summary>Response fields</summary>

| Field | Meaning |
|---|---|
| `stage`, `stage_name` | Predicted stage (0 to 4) and its name |
| `confidence` | Highest calibrated probability |
| `defer` | `true` when the case is deferred to a specialist |
| `threshold` | Confidence threshold used for deferral |
| `referable` | `true` when the predicted stage is 2 or higher |
| `probabilities` | Probability for each of the five stages |
| `not_fundus` | `true` when the image does not look like a retinal photograph |
| `image`, `heatmap` | Pre-processed image and Grad-CAM overlay as base64 JPEG data URLs (`heatmap` is `null` for stage 0) |

</details>

## Settings

At the top of `engine.py`:

| Setting | Meaning |
|---|---|
| `TEMPS` | Per-model temperatures, fitted on the EyePACS validation set |
| `TE` | Extra temperature applied to the ensemble |
| `TAU = 0.5013` | Deferral threshold (defer when confidence is below 0.4987) |

## Repository structure

```
dr-defer/
├── best_512_s0.pt     trained weights, seed 0
├── best_512_s1.pt     trained weights, seed 1
├── best_512_s2.pt     trained weights, seed 2
├── engine.py          model, calibration, deferral rule, Grad-CAM
├── server.py          FastAPI server
├── requirements.txt   Python dependencies
└── static/
    └── index.html     web interface
```

## Live demo

The same engine runs as a public web app on a Hugging Face Space (CPU): **https://huggingface.co/spaces/ujwalreddy18/dr-defer**

A grade can take a few seconds on CPU. Please do not upload real patient data to the public demo.

## Privacy and data

- Uploaded images are processed in memory and are never saved.
- The local server listens on `127.0.0.1` only. Do not expose it publicly with real patient data.
- The training images are not included. The models were trained on the Kaggle EyePACS Diabetic Retinopathy Detection data and externally tested on APTOS 2019. Both are used under their competition terms, which restrict redistribution of the images.

## Tech stack

Python, PyTorch, timm (EfficientNet-B0), OpenCV, NumPy, Pillow, FastAPI, Uvicorn, HTML/CSS/JavaScript, Kaggle notebooks for training, Hugging Face Spaces for hosting.

## Team

Team 219, guided by Mr. P. Radhakrishnan, Assistant Professor, School of Computer Science and AI, SR University.

| Name | Enrolment no. |
|---|---|
| K. Ujwal Reddy | 2303A51058 |
| J. Sreeja | 2303A51056 |
| G. Varshitha Reddy | 2303A51053 |

## Disclaimer

DR-Defer is a research prototype built for a university capstone. It is not a medical device, has not been clinically validated, and does not provide medical advice or diagnosis.
