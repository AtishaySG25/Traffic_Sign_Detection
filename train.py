"""Train the from-scratch CNN on the GTSRB traffic sign dataset.

	python train.py --epochs 10 --conv-blocks 2

This is the maintained training pipeline for the cnn-from-scratch branch:
data loading (data_utils.py) and the model architecture (model.py) are
shared with ablation.py so the same pipeline can be run repeatedly with
different architecture choices without copy-pasting it.
"""

import argparse
import time

from keras.utils import to_categorical

from data_utils import IMAGE_SIZE, load_dataset, load_label_names, make_augmented_dataset, preprocess_batch
from evaluate import evaluate_model
from model import build_model


def main():
	parser = argparse.ArgumentParser(description="Train the from-scratch traffic sign CNN")
	parser.add_argument("--data-dir", default="myData")
	parser.add_argument("--labels", default="labels.csv")
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--steps-per-epoch", type=int, default=None, help="Defaults to len(train)//batch-size")
	parser.add_argument("--batch-size", type=int, default=50)
	parser.add_argument("--conv-blocks", type=int, default=2)
	parser.add_argument("--base-filters", type=int, default=60)
	parser.add_argument("--no-batchnorm", action="store_true")
	parser.add_argument("--output", default="model_trained.keras")
	args = parser.parse_args()

	print("Loading dataset...")
	(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(args.data_dir)
	label_names = load_label_names(args.labels)
	num_classes = len(label_names)
	print(f"Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}, classes {num_classes}")

	X_train_p = preprocess_batch(X_train)
	X_val_p = preprocess_batch(X_val)
	X_test_p = preprocess_batch(X_test)

	y_train_cat = to_categorical(y_train, num_classes)
	y_val_cat = to_categorical(y_val, num_classes)

	train_ds = make_augmented_dataset(X_train_p, y_train_cat, args.batch_size)

	model = build_model(
		input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 1),
		num_classes=num_classes,
		num_conv_blocks=args.conv_blocks,
		base_filters=args.base_filters,
		use_batchnorm=not args.no_batchnorm,
	)
	model.summary()

	steps_per_epoch = args.steps_per_epoch or max(len(X_train_p) // args.batch_size, 1)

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
	evaluate_model(model, X_test_p, y_test, label_names)


if __name__ == "__main__":
	main()
