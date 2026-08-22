# Traffic Sign Detection — Transfer Learning (MobileNetV2)

A MobileNetV2-based classifier for German traffic signs (GTSRB, 43 classes).
This is the `transfer-learning` branch: a pretrained ImageNet backbone with a
small classification head on top, benchmarked against the `cnn-from-scratch`
branch's hand-designed CNN. See [Results](#results) for the comparison and,
importantly, *why* the custom model wins here.

> **Status:** model trained and evaluated.

## Project structure

```
.
├── data_utils.py                       # Image loading, split, augmentation (shared with cnn-from-scratch)
├── transfer_preprocessing.py           # RGB resize/normalize pipeline for MobileNetV2 (96x96, lazy tf.data for training)
├── model_transfer.py                   # MobileNetV2 + classification head, optional fine-tuning
├── train_transfer.py                   # Main training entrypoint -> model_transfer.keras
├── ablation_transfer.py                # Frozen vs fine-tuned backbone comparison -> ablation_transfer_results.csv
├── evaluate.py                         # Confusion matrix + per-class precision/recall/F1 (shared)
├── test_static_images.py               # CLI: run a trained model on image files/folders
├── Code.py / RMTC_Project.ipynb        # Original single-script version (unrelated to this branch's pipeline)
├── labels.csv                          # ClassId -> sign name mapping
├── requirements.txt
├── model_transfer.keras                # Trained transfer-learning model
├── ablation_transfer_results.csv
├── results_transfer_confusion_matrix.png
├── results_transfer_classification_report.txt
└── myData/                             # Training images, one folder per class (not for review)
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

## Usage

**Train the final model:**
```bash
python train_transfer.py --epochs 15 --steps-per-epoch 500
```

**Compare frozen vs fine-tuned backbone:**
```bash
python ablation_transfer.py --epochs 5 --steps-per-epoch 500
```

**Fine-tune instead of using a frozen backbone:**
```bash
python train_transfer.py --fine-tune-from 104
```
(Automatically uses a lower learning rate, 1e-5 instead of 1e-3, for
fine-tuning — training unfrozen pretrained weights at head-training LR risks
destroying the ImageNet features.)

**Evaluate a saved model:**
```bash
python evaluate.py --model model_transfer.keras
```

## Model

- Input: 32x32 source images resized to 96x96 RGB, normalized with
  `keras.applications.mobilenet_v2.preprocess_input`
- Backbone: `MobileNetV2` (ImageNet weights), `include_top=False`,
  `GlobalAveragePooling2D` -> `Dense(128, relu)` -> `Dropout(0.3)` ->
  `Dense(43, softmax)`
- Training set is resized/normalized/augmented lazily via a `tf.data`
  pipeline rather than materialized as one array upfront — the full
  preprocessed training set would be ~2.4GB in float32 RGB
- Augmentation: same random translation/zoom/shear/rotation layers as the
  `cnn-from-scratch` branch (`data_utils.build_augmentation_stack`)

## Results

### Frozen vs fine-tuned (5 epochs, 500 steps/epoch, for fast comparison)

| Config | Trainable params | Test accuracy | Inference latency |
|---|---|---|---|
| **`frozen`** | 169,515 | **83.28%** | 19.8ms |
| `finetune_last50` | 2,024,619 | 80.20% | 39.4ms |

Frozen won — consistent with the `cnn-from-scratch` branch's finding that the
"expected best practice" didn't automatically pay off here. Fine-tuning at a
cautious 1e-5 learning rate was still improving, not overfit or broken, but
hadn't caught up to the frozen baseline in 5 epochs, and roughly doubles
inference latency for it. Frozen feature extraction was chosen for the full
training run.

### Final model (`frozen`, full 15-epoch training)

- **Test accuracy: 87%**, weighted F1: 0.87 (6,939 test images)
- 169,515 trainable params (2.4M total, 2.26M frozen in the backbone)
- ~19.8ms/image inference (CPU) — vs. ~3.5ms for the `cnn-from-scratch` model
- Full per-class report: `results_transfer_classification_report.txt`;
  confusion matrix: `results_transfer_confusion_matrix.png`

**Weakest classes are almost all speed-limit signs**, not the small/rare
classes that hurt the from-scratch model:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Speed limit (70km/h) | 0.91 | 0.53 | 0.67 |
| Speed limit (60km/h) | 0.79 | 0.69 | 0.74 |
| Speed limit (120km/h) | 0.75 | 0.78 | 0.76 |
| Speed limit (50km/h) | 0.67 | 0.90 | 0.77 |
| End of speed limit (80km/h) | 0.96 | 0.64 | 0.77 |
| Speed limit (80km/h) | 0.73 | 0.84 | 0.78 |

6 of the 8 lowest-F1 classes are speed-limit variants that differ only by
their printed digits. This makes sense given the pipeline: source images are
natively 32x32 and get upscaled to 96x96 for MobileNetV2 — upscaling adds no
real detail, so fine digit shapes get blurred out, and the model ends up
guessing between visually similar speed-limit signs.

## Benchmark: transfer learning vs. from-scratch CNN

| | `cnn-from-scratch` | `transfer-learning` (this branch) |
|---|---|---|
| Test accuracy | **98%** | 87% |
| Weighted F1 | **0.98** | 0.87 |
| Params | 275,527 | 2,427,499 (169,515 trainable) |
| Inference latency | **~3.5ms** | ~19.8ms |
| Worst classes | Smallest/rarest classes (data imbalance) | Speed-limit digit confusion (resolution loss) |

**The custom-designed CNN wins clearly here, on every axis** — accuracy,
latency, and size. This isn't the "transfer learning always wins" story;
it's a case where a backbone pretrained on natural photos is a poor match
for tiny, low-resolution, non-photographic icon images, while a small CNN
built and tuned for exactly this input (32x32 grayscale, histogram
equalized) fits the actual problem better. The from-scratch model is the one
that should go into the live demo.

## Roadmap

- [x] MobileNetV2 transfer-learning pipeline (shared data/eval code with `cnn-from-scratch`)
- [x] Frozen vs fine-tuned backbone comparison
- [x] Full training + metrics + benchmark writeup against `cnn-from-scratch`
- [ ] Live interactive web demo (webcam/upload in-browser), deployed publicly
- [ ] Grad-CAM visualization of predictions
- [ ] Unit tests + CI
