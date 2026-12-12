# DR-Defer

**An Uncertainty-Aware and Explainable EfficientNet Ensemble Framework for Reliable Diabetic Retinopathy Grading**

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/ujwalreddy18/dr-defer)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-ee4c2c)
![Status](https://img.shields.io/badge/Status-research%20prototype-lightgrey)

**Live demo:** https://huggingface.co/spaces/ujwalreddy18/dr-defer

> **Research use only. Not a medical device.** DR-Defer grades the severity of diabetic retinopathy in patients who already have diabetes. It does not detect diabetes, and it must not be used to make clinical decisions.

Capstone project, Team 219, School of Computer Science and AI, SR University, Warangal.

---

## What it does

Diabetic retinopathy (DR) damages the blood vessels of the retina and is graded on five stages from a retinal (fundus) photograph:

| Stage | Name |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative |

Most classifiers always give an answer, even for an image they cannot read. DR-Defer is built to know when it is unsure:

1. **Grades** the photograph with an ensemble of three EfficientNet-B0 networks.
2. **Calibrates** the confidence with temperature scaling, so a stated 70% is close to the real chance of being right.
3. **Defers** to a human specialist when the confidence is below a threshold, instead of giving a grade.
4. **Explains** each grade with a Grad-CAM heat map that shows where the model looked.

## How it works

```
Retinal photo
  -> crop black border -> pad to square -> resize to 512 px -> JPEG q92 -> ImageNet normalise
  -> 3 x EfficientNet-B0 (seeds 0, 1, 2)
  -> per-model softmax(logits / T_i) -> average
  -> ensemble temperature TE
  -> confidence = highest probability
       confidence >= 0.4987  -> report the stage (0 to 4) + Grad-CAM heat map
       confidence <  0.4987  -> defer to a specialist (no grade)
```

- **Backbone:** EfficientNet-B0 (`timm`), ImageNet weights, 5-way output; about 16 MB per model.
- **Training:** 512 px input, AdamW, one-cycle schedule, 15 epochs, class-weighted loss. Trained on a Kaggle GPU.
- **Deferral threshold:** `TAU = 0.5013` (defer when `1 - confidence > TAU`), chosen on the validation set only so that 80% of validation cases are graded.
- **Non-retinal images:** the app checks whether the upload looks like a fundus photograph and warns when it does not.

## Results

EyePACS test set (2,166 images, split by patient):

| Metric | Value |
|---|---|
| Accuracy | 0.666 |
| Quadratic weighted kappa (QWK) | 0.749 |
| Macro F1 | 0.595 |
| Expected calibration error (ECE) | 0.033 |
| Referable DR (stage 2+): AUC / sensitivity / specificity | 0.925 / 78.0% / 90.2% |

With deferral, 80.5% of cases are graded automatically at accuracy 0.726 and QWK 0.815, and 19.5% are deferred.

External test on APTOS 2019 (3,662 images, never used for training or tuning): accuracy 0.642, QWK 0.863, ECE 0.091, 92.3% graded automatically. The threshold does not transfer unchanged to a new dataset, so a new site needs its own calibration.

**Known limits:** macro F1 (0.595) shows the rarer stages are weaker than the common ones; sensitivity for referable DR is 78%, which is not enough for screening; training used a subset of one main dataset; there is no clinical validation.

## Repository structure

```
dr-defer/
  best_512_s0.pt      trained weights, seed 0
  best_512_s1.pt      trained weights, seed 1
  best_512_s2.pt      trained weights, seed 2
  engine.py           model, calibration, deferral rule, Grad-CAM (no UI code)
  server.py           FastAPI server
  requirements.txt    Python dependencies
  static/
    index.html        single-page web interface
```

## Run it locally

Requires Python 3.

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

Inference runs on CPU if no GPU is available; a GPU is used automatically when present.

## API

`POST /api/predict` with a multipart form field named `file` (an image, up to 20 MB).

```bash
curl -F "file=@retina.jpg" http://127.0.0.1:8000/api/predict
```

The JSON response contains:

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

## Settings

At the top of `engine.py`:

- `TEMPS`: per-model temperatures fitted on the EyePACS validation set.
- `TE`: extra temperature applied to the ensemble.
- `TAU = 0.5013`: deferral threshold (defer when confidence is below 0.4987).

## Live demo

The same engine runs as a public web app on a free Hugging Face Space (CPU): **https://huggingface.co/spaces/ujwalreddy18/dr-defer**

The Space runs on CPU, so a grade can take a few seconds. Please do not upload real patient data to the public demo.

## Privacy and data

- Uploaded images are processed in memory and are never saved.
- The local server listens on `127.0.0.1` only. Do not expose it publicly with real patient data.
- The training images are not included. The models were trained on the Kaggle EyePACS Diabetic Retinopathy Detection data and externally tested on APTOS 2019. Both are used under their competition terms, which restrict redistribution of the images.

## Tech stack

Python, PyTorch, timm (EfficientNet-B0), OpenCV, NumPy, Pillow, FastAPI, Uvicorn, hand-written HTML, CSS and JavaScript, Kaggle notebooks for training, Hugging Face Spaces for hosting.

## Team

- K. Ujwal Reddy (2303A51058)
- J. Sreeja (2303A51056)
- G. Varshitha Reddy (2303A51053)

Guide: Mr. P. Radhakrishnan, Assistant Professor, School of Computer Science and AI, SR University.

## Disclaimer

DR-Defer is a research prototype built for a university capstone. It is not a medical device, has not been clinically validated, and does not provide medical advice or diagnosis.
