"""Frozen-vs-fine-tuned comparison for the MobileNetV2 transfer-learning model.

Mirrors ablation.py on the cnn-from-scratch branch: trains a couple of
variants under a reduced epoch budget and records accuracy/params/train-time/
inference-latency, so the final choice (frozen feature extraction vs
fine-tuning the top of the backbone) is backed by numbers.

	python ablation_transfer.py --epochs 5 --steps-per-epoch 500
"""

import argparse
import csv
import gc
import time

import keras
from keras.utils import to_categorical

from data_utils import load_dataset, load_label_names
from model_transfer import build_transfer_model
from transfer_preprocessing import TRANSFER_IMAGE_SIZE, make_transfer_train_dataset, preprocess_batch_rgb

# MobileNetV2 (96x96 input) has 154 layers total; fine-tuning from 104
# unfreezes roughly the last third (the higher-level feature blocks).
CONFIGS = [
	{"name": "frozen", "fine_tune_from": None, "learning_rate": 0.001},
	# Fine-tuning uses a much lower learning rate than head-only training --
	# 0.001 on unfrozen pretrained weights risks destroying the ImageNet features.
	{"name": "finetune_last50", "fine_tune_from": 104, "learning_rate": 1e-5},
]


def run_sweep(data_dir, labels_csv, epochs, steps_per_epoch, batch_size, output_csv):
	(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(data_dir)
	num_classes = len(load_label_names(labels_csv))

	X_val_p = preprocess_batch_rgb(X_val)
	X_test_p = preprocess_batch_rgb(X_test)
	y_train_cat = to_categorical(y_train, num_classes)
	y_val_cat = to_categorical(y_val, num_classes)
	y_test_cat = to_categorical(y_test, num_classes)

	train_ds = make_transfer_train_dataset(X_train, y_train_cat, batch_size)
	steps = steps_per_epoch or max(len(X_train) // batch_size, 1)
	results = []
	fieldnames = [
		"config",
		"fine_tune_from",
		"total_params",
		"trainable_params",
		"test_accuracy",
		"test_loss",
		"train_time_sec",
		"inference_latency_ms",
	]

	for cfg in CONFIGS:
		print(f"\n=== Config: {cfg['name']} ===")
		model = build_transfer_model(
			input_shape=(TRANSFER_IMAGE_SIZE[0], TRANSFER_IMAGE_SIZE[1], 3),
			num_classes=num_classes,
			fine_tune_from=cfg["fine_tune_from"],
			learning_rate=cfg["learning_rate"],
		)
		num_params = model.count_params()
		trainable_params = sum(w.shape.num_elements() for w in model.trainable_weights)

		start = time.time()
		model.fit(
			train_ds,
			steps_per_epoch=steps,
			epochs=epochs,
			validation_data=(X_val_p, y_val_cat),
			verbose=2,
		)
		train_time = time.time() - start

		test_loss, test_acc = model.evaluate(X_test_p, y_test_cat, verbose=0)

		warmup = min(200, len(X_test_p))
		start = time.time()
		model.predict(X_test_p[:warmup], verbose=0)
		infer_latency_ms = (time.time() - start) / warmup * 1000

		row = {
			"config": cfg["name"],
			"fine_tune_from": cfg["fine_tune_from"],
			"total_params": num_params,
			"trainable_params": trainable_params,
			"test_accuracy": round(test_acc, 4),
			"test_loss": round(test_loss, 4),
			"train_time_sec": round(train_time, 1),
			"inference_latency_ms": round(infer_latency_ms, 3),
		}
		results.append(row)

		# Write after every config (not just at the end) so a kill/interruption
		# during a later config doesn't lose already-completed results.
		write_header = len(results) == 1
		with open(output_csv, "a" if not write_header else "w", newline="") as f:
			writer = csv.DictWriter(f, fieldnames=fieldnames)
			if write_header:
				writer.writeheader()
			writer.writerow(row)
		print(f"Saved result for {cfg['name']} to {output_csv}")

		# Free the model/graph before building the next config -- this process
		# is memory-constrained (~7.5GB total) and repeated model creation
		# without clearing the backend session accumulates memory.
		del model
		keras.backend.clear_session()
		gc.collect()

	print()
	for r in results:
		print(r)

	return results


def main():
	parser = argparse.ArgumentParser(description="Compare frozen vs fine-tuned MobileNetV2")
	parser.add_argument("--data-dir", default="myData")
	parser.add_argument("--labels", default="labels.csv")
	parser.add_argument("--epochs", type=int, default=5)
	parser.add_argument("--steps-per-epoch", type=int, default=500)
	parser.add_argument("--batch-size", type=int, default=50)
	parser.add_argument("--output", default="ablation_transfer_results.csv")
	args = parser.parse_args()

	run_sweep(args.data_dir, args.labels, args.epochs, args.steps_per_epoch, args.batch_size, args.output)


if __name__ == "__main__":
	main()
