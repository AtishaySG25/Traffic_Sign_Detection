# Traffic Sign Detection

A German traffic sign classifier (GTSRB, 43 classes), built two ways and
benchmarked against each other:

- **[`cnn-from-scratch`](https://github.com/AtishaySG25/Traffic_Sign_Detection/tree/cnn-from-scratch)**
  — a hand-designed CNN, with architecture (depth, filter width, batch norm)
  chosen via an ablation study rather than copied from a reference model.
- **[`transfer-learning`](https://github.com/AtishaySG25/Traffic_Sign_Detection/tree/transfer-learning)**
  — a MobileNetV2 backbone pretrained on ImageNet, with frozen vs. fine-tuned
  variants compared before picking a final setup.

Both branches share the same data split and evaluation code so the
comparison below is apples-to-apples. Each branch's README has the full
writeup (setup, usage, ablation details, per-class weaknesses); this page is
just the summary.

## Benchmark

| | `cnn-from-scratch` | `transfer-learning` |
|---|---|---|
| Test accuracy | **98%** | 87% |
| Weighted F1 | **0.98** | 0.87 |
| Params | 275,527 | 2,427,499 (169,515 trainable) |
| Inference latency (CPU) | **~3.5ms** | ~19.8ms |
| Worst classes | Smallest/rarest classes (data imbalance) | Speed-limit digit confusion (resolution loss) |

**The custom-designed CNN wins on every axis** — accuracy, latency, and
size. This isn't a "transfer learning always wins" result: MobileNetV2's
ImageNet-pretrained features are a poor match for tiny (32x32, upscaled to
96x96) non-photographic icon images, and it specifically struggles telling
speed-limit signs apart once the upscale blurs out the digits. A small CNN
architected and tuned for the actual input (32x32 grayscale, histogram
equalized) fits this problem better than an off-the-shelf pretrained
backbone. See the `transfer-learning` branch README for the full breakdown.

## Why two branches

Rather than picking one approach and hoping it's right, both were built,
evaluated with the same methodology, and compared on real numbers. That
comparison — including the finding that the "obviously better" pretrained
approach actually loses here, and being able to explain why — is the point.

## Status

- [x] Ablation-driven custom CNN, full metrics (`cnn-from-scratch`)
- [x] MobileNetV2 transfer learning, frozen/fine-tune comparison (`transfer-learning`)
- [x] Cross-branch benchmark
- [ ] Live interactive web demo (webcam/upload in-browser), deployed publicly
- [ ] Grad-CAM visualization of predictions
- [ ] Unit tests + CI
