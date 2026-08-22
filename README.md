# Traffic Sign Detection — CNN from Scratch

A hand-designed CNN classifier for German traffic signs (GTSRB, 43 classes),
with a live webcam demo. This is the `cnn-from-scratch` branch: every layer,
filter count, and depth choice is architected and tuned here (via a small
ablation study, not copied from a reference model), as opposed to the
`transfer-learning` branch, which fine-tunes a pretrained backbone for
comparison. See [Results](#results) for the benchmark numbers behind that
comparison.

> **Status:** model trained and evaluated. See [Roadmap](#roadmap) for
> what's left (live web demo, deployment).

## Project structure

```
.
├── data_utils.py            # Image loading, preprocessing, stratified split, augmentation
├── model.py                 # Parameterized CNN builder (conv blocks, filters, batch norm)
├── train.py                 # Main training entrypoint -> model_trained.keras
├── ablation.py               # Architecture sweep (depth/batchnorm/filters) -> ablation_results.csv
├── evaluate.py               # Confusion matrix + per-class precision/recall/F1
├── test_static_images.py     # CLI: run the trained model on image files/folders
├── Code.py                   # Original single-script version (training + webcam demo)
├── RMTC_Project.ipynb        # Same, notebook form (kept for exploration history)
├── labels.csv                # ClassId -> sign name mapping
├── requirements.txt
├── model_trained.keras       # Trained model (Keras native format)
├── ablation_results.csv      # Ablation sweep results (see Results)
├── results_confusion_matrix.png
├── results_classification_report.txt
└── myData/                   # Training images, one folder per class (not for review)
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

## Usage

**Train the final architecture** (produces `model_trained.keras`):
```bash
python train.py --conv-blocks 3 --base-filters 60 --epochs 15 --steps-per-epoch 500
```

**Re-run the architecture ablation sweep:**
```bash
python ablation.py --epochs 5 --steps-per-epoch 500
```

**Evaluate a saved model** (confusion matrix + classification report):
```bash
python evaluate.py --model model_trained.keras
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
- Architecture: parameterized CNN (`model.py`) — configurable conv block count,
  filter width, and optional batch norm, so architecture choices are swept
  (`ablation.py`) rather than hand-picked once
- Augmentation: random translation/zoom/shear/rotation, applied as Keras
  preprocessing layers inside a `tf.data` pipeline
- **Chosen architecture:** 3 conv blocks, batch norm, base 60 filters — picked
  from the ablation sweep below for its accuracy/size/latency trade-off

## Results

### Architecture ablation (5 epochs, 500 steps/epoch, for fast comparison)

| Config | Conv blocks | Batch norm | Params | Test accuracy | Inference latency |
|---|---|---|---|---|---|
| `2blocks_nobn` | 2 | No | 1,098,023 | 96.11% | 11.6ms |
| `2blocks_bn` | 2 | Yes | 1,100,743 | 95.63% | 7.5ms |
| **`3blocks_bn`** | **3** | **Yes** | **275,527** | 94.03% | **3.5ms** |
| `4blocks_bn` | 4 | Yes | 99,371 | 82.06% | 4.0ms |

Notes:
- Batch norm didn't clearly help at this short budget — `2blocks_nobn`
  slightly beat `2blocks_bn` on final test accuracy, though BN converged
  faster in early epochs.
- `3blocks_bn` was chosen for the full training run: ~4x fewer parameters
  and ~3x lower inference latency than the 2-block models for only ~2 points
  less (sweep-budget) accuracy — the better trade-off for a live, real-time
  demo where inference speed matters.
- `4blocks_bn` was still underfitting at 5 epochs (rising accuracy, high
  loss) — not a fair read on its ceiling, just too little training for this
  comparison.

### Final model (`3blocks_bn`, full 15-epoch training)

- **Test accuracy: 98%**, weighted F1: 0.98 (6,939 test images)
- 275,527 parameters, ~3.5ms/image inference (CPU)
- Full per-class report: `results_classification_report.txt`; confusion
  matrix: `results_confusion_matrix.png`
- Weakest classes — mostly the smallest ones in the dataset, a class-imbalance
  signature rather than a model flaw:
  - **Pedestrians**: precision 0.79, recall 1.00 — model over-predicts this
    class (false positives from other classes), but never misses a real one
  - **Speed limit (20km/h)**: recall 0.87 on only 15 test samples, the
    smallest class in the dataset
  - **Bicycles crossing** / **Go straight or left**: recall ~0.85-0.86, both
    also small classes (48 and 36 test samples)

## Roadmap

- [x] Replace hardcoded local paths and deprecated Keras calls (`fit_generator`, `Adam(lr=...)`)
- [x] Switch from pickle to native `.keras` save/load for the trained model
- [x] `requirements.txt` / pinned environment
- [x] Parameterized architecture + ablation study + full metrics (confusion matrix, per-class report)
- [ ] Benchmark against the `transfer-learning` branch (MobileNetV2) and write up the comparison
- [ ] Live interactive web demo (webcam/upload in-browser), deployed publicly (Hugging Face Spaces / Streamlit Cloud)
- [ ] Real detection (localize signs in a full scene, not just classify a cropped frame)
- [ ] Grad-CAM visualization of predictions
- [ ] Unit tests + CI
