import argparse
import os
import sys
from typing import List

import cv2
import numpy as np
import pandas as pd
from keras.models import load_model


IMAGE_SIZE = (32, 32)
THRESHOLD = 0.75


def read_label_names(labels_csv_path: str) -> List[str]:
	if not os.path.isfile(labels_csv_path):
		raise FileNotFoundError(f"labels.csv not found at: {labels_csv_path}")
	data = pd.read_csv(labels_csv_path)
	if "Name" not in data.columns:
		raise ValueError("labels.csv must contain a 'Name' column")
	return data["Name"].tolist()


def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	eq = cv2.equalizeHist(gray)
	norm = eq.astype(np.float32) / 255.0
	return norm


def load_images(paths: List[str]) -> List[str]:
	all_files: List[str] = []
	for p in paths:
		if os.path.isdir(p):
			for root, _, files in os.walk(p):
				for f in files:
					if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
						all_files.append(os.path.join(root, f))
		elif os.path.isfile(p):
			all_files.append(p)
		else:
			print(f"Warning: path not found or unsupported: {p}", file=sys.stderr)
	all_files.sort()
	return all_files


def predict_on_images(model_path: str, labels_csv_path: str, input_paths: List[str], show: bool) -> None:
	# Load model
	if not os.path.isfile(model_path):
		raise FileNotFoundError(f"Model file not found: {model_path}")
	model = load_model(model_path)

	# Labels
	label_names = read_label_names(labels_csv_path)

	# Collect images
	image_files = load_images(input_paths)
	if not image_files:
		raise RuntimeError("No image files found in the provided paths.")

	for img_path in image_files:
		img_bgr = cv2.imread(img_path)
		if img_bgr is None:
			print(f"Failed to read image: {img_path}", file=sys.stderr)
			continue

		img_bgr_resized = cv2.resize(img_bgr, IMAGE_SIZE)
		proc = preprocess_image(img_bgr_resized)
		proc_batch = proc.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 1)

		pred = model.predict(proc_batch)
		class_index = int(np.argmax(pred, axis=-1))
		prob = float(np.max(pred))
		label = label_names[class_index] if 0 <= class_index < len(label_names) else str(class_index)

		print(f"{img_path} -> class={class_index} ({label}), prob={prob:.4f}")

		if show:
			vis = img_bgr_resized.copy()
			cv2.putText(vis, f"{class_index}: {label}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
			cv2.putText(vis, f"p={prob:.2%}", (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
			cv2.imshow("prediction", vis)
			cv2.waitKey(0)

	if show:
		cv2.destroyAllWindows()


def main():
	parser = argparse.ArgumentParser(description="Run traffic sign model on static images")
	parser.add_argument("inputs", nargs="+", help="Image file(s) or directory(ies) containing images")
	parser.add_argument("--model", default="model_trained.keras", help="Path to Keras model file (.keras)")
	parser.add_argument("--labels", default="labels.csv", help="Path to labels CSV with a 'Name' column")
	parser.add_argument("--show", action="store_true", help="Show prediction overlay for each image")
	args = parser.parse_args()

	predict_on_images(args.model, args.labels, args.inputs, args.show)


if __name__ == "__main__":
	main() 