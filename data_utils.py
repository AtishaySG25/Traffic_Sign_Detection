"""Shared data loading, preprocessing, and label utilities for the traffic sign CNN."""

import os

import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMAGE_SIZE = (32, 32)


def load_images(data_dir):
	class_ids = sorted((d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))), key=int)
	images, labels = [], []
	for class_id in class_ids:
		class_dir = os.path.join(data_dir, class_id)
		for fname in os.listdir(class_dir):
			img = cv2.imread(os.path.join(class_dir, fname))
			if img is None:
				continue
			images.append(img)
			labels.append(int(class_id))
	return np.array(images), np.array(labels)


def load_label_names(labels_csv_path):
	data = pd.read_csv(labels_csv_path)
	return data["Name"].tolist()


def preprocess_image(img_bgr):
	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	eq = cv2.equalizeHist(gray)
	return (eq / 255.0).astype(np.float32)


def preprocess_batch(images):
	processed = np.array([preprocess_image(img) for img in images])
	return processed.reshape(processed.shape + (1,))


def load_dataset(data_dir, test_ratio=0.2, val_ratio=0.2, random_state=42):
	"""Load images from data_dir and split into train/val/test.

	Stratified and seeded so splits are reproducible and class-balanced
	across all three sets (the raw GTSRB class counts are uneven).
	"""
	images, labels = load_images(data_dir)
	X_train, X_test, y_train, y_test = train_test_split(
		images, labels, test_size=test_ratio, random_state=random_state, stratify=labels
	)
	X_train, X_val, y_train, y_val = train_test_split(
		X_train, y_train, test_size=val_ratio, random_state=random_state, stratify=y_train
	)
	return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_augmentation_stack():
	"""Keras 3 layer-based replacement for the old ImageDataGenerator.

	Matches the original shift/zoom/shear/rotation augmentation, but as
	layers applied inside a tf.data pipeline instead of the removed
	keras.preprocessing.image.ImageDataGenerator.
	"""
	return keras.Sequential(
		[
			keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
			keras.layers.RandomZoom(height_factor=0.2),
			keras.layers.RandomShear(x_factor=0.1, y_factor=0.1),
			keras.layers.RandomRotation(factor=10 / 360),
		]
	)


def make_augmented_dataset(X, y, batch_size):
	"""Infinite, shuffled, augmented tf.data pipeline for model.fit(steps_per_epoch=...)."""
	augment = build_augmentation_stack()
	ds = tf.data.Dataset.from_tensor_slices((X, y))
	ds = ds.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)
	ds = ds.batch(batch_size)
	ds = ds.map(lambda images, labels: (augment(images, training=True), labels), num_parallel_calls=tf.data.AUTOTUNE)
	ds = ds.repeat()
	return ds.prefetch(tf.data.AUTOTUNE)
