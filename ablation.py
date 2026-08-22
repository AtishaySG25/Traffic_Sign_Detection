"""Architecture ablation sweep for the from-scratch CNN.

Trains a handful of architecture variants (depth, filter width, batch norm)
under a reduced epoch/step budget so the sweep finishes quickly, and records
accuracy, parameter count, training time, and inference latency for each so
the final architecture choice is backed by numbers, not guesswork.

	python ablation.py --epochs 5 --steps-per-epoch 500

Once you've picked a winner, retrain it for real with train.py using the
full epoch/step budget.
"""

import argparse
import csv
import time

from keras.utils import to_categorical

from data_utils import IMAGE_SIZE, load_dataset, load_label_names, make_augmented_dataset, preprocess_batch
from model import build_model

CONFIGS = [
	{"name": "2blocks_nobn", "num_conv_blocks": 2, "base_filters": 60, "use_batchnorm": False},
	{"name": "2blocks_bn", "num_conv_blocks": 2, "base_filters": 60, "use_batchnorm": True},
	{"name": "3blocks_bn", "num_conv_blocks": 3, "base_filters": 60, "use_batchnorm": True},
	{"name": "4blocks_bn", "num_conv_blocks": 4, "base_filters": 32, "use_batchnorm": True},
]


def run_sweep(data_dir, labels_csv, epochs, steps_per_epoch, batch_size, output_csv):
	(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(data_dir)
	num_classes = len(load_label_names(labels_csv))

	X_train_p = preprocess_batch(X_train)
	X_val_p = preprocess_batch(X_val)
	X_test_p = preprocess_batch(X_test)
	y_train_cat = to_categorical(y_train, num_classes)
	y_val_cat = to_categorical(y_val, num_classes)
	y_test_cat = to_categorical(y_test, num_classes)

	train_ds = make_augmented_dataset(X_train_p, y_train_cat, batch_size)

	steps = steps_per_epoch or max(len(X_train_p) // batch_size, 1)
	results = []

	for cfg in CONFIGS:
		print(f"\n=== Config: {cfg['name']} ===")
		model = build_model(
			input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 1),
			num_classes=num_classes,
			num_conv_blocks=cfg["num_conv_blocks"],
			base_filters=cfg["base_filters"],
			use_batchnorm=cfg["use_batchnorm"],
		)
		num_params = model.count_params()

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

		results.append(
			{
				"config": cfg["name"],
				"conv_blocks": cfg["num_conv_blocks"],
				"base_filters": cfg["base_filters"],
				"batchnorm": cfg["use_batchnorm"],
				"params": num_params,
				"test_accuracy": round(test_acc, 4),
				"test_loss": round(test_loss, 4),
				"train_time_sec": round(train_time, 1),
				"inference_latency_ms": round(infer_latency_ms, 3),
			}
		)

	with open(output_csv, "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=results[0].keys())
		writer.writeheader()
		writer.writerows(results)

	print(f"\nSaved ablation results to {output_csv}\n")
	for r in results:
		print(r)

	return results


def main():
	parser = argparse.ArgumentParser(description="Run the architecture ablation sweep")
	parser.add_argument("--data-dir", default="myData")
	parser.add_argument("--labels", default="labels.csv")
	parser.add_argument("--epochs", type=int, default=5, help="Reduced epoch count for a fast sweep")
	parser.add_argument("--steps-per-epoch", type=int, default=500)
	parser.add_argument("--batch-size", type=int, default=50)
	parser.add_argument("--output", default="ablation_results.csv")
	args = parser.parse_args()

	run_sweep(args.data_dir, args.labels, args.epochs, args.steps_per_epoch, args.batch_size, args.output)


if __name__ == "__main__":
	main()
