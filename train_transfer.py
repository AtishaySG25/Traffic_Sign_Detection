"""Train the MobileNetV2 transfer-learning model on the GTSRB dataset.

Counterpart to train.py on the cnn-from-scratch branch: same data split
(data_utils.load_dataset) and same evaluation (evaluate.py), different
architecture, so the two branches produce a directly comparable benchmark.

	python train_transfer.py --epochs 10 --steps-per-epoch 500
	python train_transfer.py --epochs 5 --fine-tune-from 100   # fine-tune the top of the backbone
"""

import argparse
import time

from keras.utils import to_categorical

from data_utils import load_dataset, load_label_names
from evaluate import evaluate_model
from model_transfer import build_transfer_model
from transfer_preprocessing import TRANSFER_IMAGE_SIZE, make_transfer_train_dataset, preprocess_batch_rgb


def main():
	parser = argparse.ArgumentParser(description="Train the MobileNetV2 transfer-learning traffic sign model")
	parser.add_argument("--data-dir", default="myData")
	parser.add_argument("--labels", default="labels.csv")
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--steps-per-epoch", type=int, default=None, help="Defaults to len(train)//batch-size")
	parser.add_argument("--batch-size", type=int, default=50)
	parser.add_argument("--fine-tune-from", type=int, default=None, help="Unfreeze backbone layers from this index onward")
	parser.add_argument(
		"--learning-rate",
		type=float,
		default=None,
		help="Defaults to 0.001 (frozen backbone) or 1e-5 (fine-tuning) based on --fine-tune-from",
	)
	parser.add_argument("--output", default="model_transfer.keras")
	args = parser.parse_args()

	learning_rate = args.learning_rate
	if learning_rate is None:
		learning_rate = 1e-5 if args.fine_tune_from is not None else 0.001

	print("Loading dataset...")
	(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(args.data_dir)
	label_names = load_label_names(args.labels)
	num_classes = len(label_names)
	print(f"Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}, classes {num_classes}")

	# Train stays raw uint8 here -- resize/normalize/augment happen lazily
	# per-batch inside make_transfer_train_dataset to avoid materializing a
	# ~2.4GB float32 array upfront. Val/test are small enough to preprocess
	# eagerly, matching evaluate.py's numpy-array interface.
	X_val_p = preprocess_batch_rgb(X_val)
	X_test_p = preprocess_batch_rgb(X_test)

	y_train_cat = to_categorical(y_train, num_classes)
	y_val_cat = to_categorical(y_val, num_classes)

	train_ds = make_transfer_train_dataset(X_train, y_train_cat, args.batch_size)

	model = build_transfer_model(
		input_shape=(TRANSFER_IMAGE_SIZE[0], TRANSFER_IMAGE_SIZE[1], 3),
		num_classes=num_classes,
		fine_tune_from=args.fine_tune_from,
		learning_rate=learning_rate,
	)
	model.summary()

	steps_per_epoch = args.steps_per_epoch or max(len(X_train) // args.batch_size, 1)

	start = time.time()
	model.fit(
		train_ds,
		steps_per_epoch=steps_per_epoch,
		epochs=args.epochs,
		validation_data=(X_val_p, y_val_cat),
	)
	train_time = time.time() - start

	model.save(args.output)
	print(f"Saved model to {args.output} (trained in {train_time:.1f}s)")

	print("\nTest set evaluation:")
	evaluate_model(model, X_test_p, y_test, label_names, save_prefix="results_transfer")


if __name__ == "__main__":
	main()
