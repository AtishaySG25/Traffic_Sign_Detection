# Traffic Sign Detection

A CNN-based classifier for German traffic signs (GTSRB), with a live webcam
demo. Trains on 43 sign classes and predicts in real time from a camera feed
or static images.

> **Status:** work in progress. See [Roadmap](#roadmap) for what's planned
> next (live web demo, transfer-learning model, real detection).

## Project structure

```
.
├── Code.py                 # Training pipeline + live webcam inference (script form)
├── RMTC_Project.ipynb      # Same pipeline, notebook form (exploration/experiments)
├── test_static_images.py   # CLI: run the trained model on image files/folders
├── labels.csv              # ClassId -> sign name mapping
├── model_trained.keras     # Trained model (Keras native format)
└── myData/                 # Training images, one folder per class (not for review)
```

## Setup

```bash
pip install -r requirements.txt   # TODO: add requirements.txt (tensorflow/keras, opencv-python, scikit-learn, pandas, matplotlib)
```

## Usage

**Train** (produces `model_trained.keras`):
```bash
python Code.py
```

**Run on static images:**
```bash
python test_static_images.py path/to/image_or_folder --show
```

**Live webcam demo:**
Run the webcam cells at the bottom of `Code.py` / `RMTC_Project.ipynb` with a
camera connected. Press `q` to quit.

## Model

- Input: 32x32 grayscale, histogram-equalized
- Architecture: small CNN (2x Conv(60,5x5) -> pool -> 2x Conv(30,3x3) -> pool -> dropout -> dense)
- Augmentation: shift/zoom/shear/rotation via `ImageDataGenerator`

## Results

<!-- TODO: fill in after retraining -- test accuracy, confusion matrix,
     per-class precision/recall, sample predictions -->

## Roadmap

- [ ] Replace hardcoded local paths and deprecated Keras calls (`fit_generator`, `Adam(lr=...)`) — **done**
- [ ] Switch from pickle to native `.keras` save/load for the trained model — **done**
- [ ] `requirements.txt` / pinned environment
- [ ] Retrain with a transfer-learning backbone (MobileNetV2) + report real metrics
- [ ] Live interactive web demo (webcam/upload in-browser), deployed publicly (Hugging Face Spaces / Streamlit Cloud)
- [ ] Real detection (localize signs in a full scene, not just classify a cropped frame)
- [ ] Grad-CAM visualization of predictions
- [ ] Unit tests + CI
