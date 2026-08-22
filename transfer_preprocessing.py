"""RGB preprocessing for the MobileNetV2 transfer-learning model.

The from-scratch model's grayscale preprocessing (data_utils.preprocess_batch)
is cheap enough (32x32x1) to run eagerly over the whole dataset. MobileNetV2
needs larger RGB inputs (96x96x3 float32), and eagerly preprocessing the full
~22k-image training set would need ~2.4GB just for that array -- so training
uses a lazy tf.data pipeline that resizes/normalizes/augments per batch from
the raw uint8 images instead. Validation/test sets are small enough to
preprocess eagerly, matching evaluate.py's expected numpy-array interface.
"""

import cv2
import numpy as np
import tensorflow as tf
from keras.applications.mobilenet_v2 import preprocess_input

from data_utils import build_augmentation_stack

TRANSFER_IMAGE_SIZE = (96, 96)


def preprocess_image_rgb(img_bgr, target_size=TRANSFER_IMAGE_SIZE):
	img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
	resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_CUBIC).astype(np.float32)
	return resized


def preprocess_batch_rgb(images, target_size=TRANSFER_IMAGE_SIZE):
	"""Eager preprocessing for smaller (val/test) sets -- returns a numpy array."""
	processed = np.array([preprocess_image_rgb(img, target_size) for img in images])
	return preprocess_input(processed)


def _resize_and_normalize(images_uint8_bgr, target_size=TRANSFER_IMAGE_SIZE):
	images_rgb = images_uint8_bgr[..., ::-1]  # cv2 loads BGR; MobileNetV2 expects RGB
	images_rgb = tf.cast(images_rgb, tf.float32)
	images_resized = tf.image.resize(images_rgb, target_size, method="bicubic")
	return preprocess_input(images_resized)


def make_transfer_train_dataset(images_uint8, labels_cat, batch_size):
	"""Lazy, shuffled, augmented, infinite tf.data pipeline for training."""
	augment = build_augmentation_stack()
	ds = tf.data.Dataset.from_tensor_slices((images_uint8, labels_cat))
	ds = ds.shuffle(buffer_size=len(images_uint8), reshuffle_each_iteration=True)
	ds = ds.batch(batch_size)
	ds = ds.map(lambda imgs, labels: (_resize_and_normalize(imgs), labels), num_parallel_calls=tf.data.AUTOTUNE)
	ds = ds.map(lambda imgs, labels: (augment(imgs, training=True), labels), num_parallel_calls=tf.data.AUTOTUNE)
	ds = ds.repeat()
	return ds.prefetch(tf.data.AUTOTUNE)
