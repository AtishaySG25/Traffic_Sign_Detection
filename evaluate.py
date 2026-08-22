"""Evaluation utilities: classification report + confusion matrix.

Run directly to evaluate a saved model against the test split:
	python evaluate.py --model model_trained.keras
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, X_test, y_test, label_names, save_prefix="results"):
	probs = model.predict(X_test, verbose=0)
	y_pred = np.argmax(probs, axis=1)

	report = classification_report(y_test, y_pred, target_names=label_names, zero_division=0)
	print(report)
	with open(f"{save_prefix}_classification_report.txt", "w") as f:
		f.write(report)

	cm = confusion_matrix(y_test, y_pred)
	fig, ax = plt.subplots(figsize=(14, 14))
	im = ax.imshow(cm, cmap="Blues")
	ax.set_xlabel("Predicted class")
	ax.set_ylabel("True class")
	ax.set_title("Confusion Matrix")
	fig.colorbar(im, fraction=0.046, pad=0.04)
	fig.tight_layout()
	fig.savefig(f"{save_prefix}_confusion_matrix.png", dpi=150)
	plt.close(fig)

	return report, cm


def main():
	parser = argparse.ArgumentParser(description="Evaluate a saved model on the test split")
	parser.add_argument("--model", default="model_trained.keras")
	parser.add_argument("--data-dir", default="myData")
	parser.add_argument("--labels", default="labels.csv")
	parser.add_argument("--output-prefix", default="results")
	args = parser.parse_args()

	from keras.models import load_model

	from data_utils import load_dataset, load_label_names, preprocess_batch

	model = load_model(args.model)
	_, _, (X_test, y_test) = load_dataset(args.data_dir)
	X_test_p = preprocess_batch(X_test)
	label_names = load_label_names(args.labels)
	evaluate_model(model, X_test_p, y_test, label_names, save_prefix=args.output_prefix)


if __name__ == "__main__":
	main()
