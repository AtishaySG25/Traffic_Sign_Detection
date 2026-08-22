"""MobileNetV2 transfer-learning model for the traffic sign classifier.

Counterpart to model.py on the cnn-from-scratch branch: same data split and
evaluate.py, different architecture, for a like-for-like benchmark.
"""

from keras import Model, layers
from keras.applications import MobileNetV2
from keras.optimizers import Adam


def build_transfer_model(
	input_shape=(96, 96, 3),
	num_classes=43,
	dense_units=128,
	dropout_rate=0.3,
	learning_rate=0.001,
	fine_tune_from=None,
):
	"""Build a MobileNetV2-based classifier.

	fine_tune_from=None: backbone fully frozen (feature extraction only).
	fine_tune_from=<int>: unfreeze backbone layers from that index onward
	for fine-tuning, while still calling the backbone in inference mode
	(training=False) so its BatchNorm statistics aren't disturbed -- the
	standard recipe for fine-tuning MobileNet-style backbones.
	"""
	base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
	base_model.trainable = fine_tune_from is not None
	if fine_tune_from is not None:
		for layer in base_model.layers[:fine_tune_from]:
			layer.trainable = False

	inputs = layers.Input(shape=input_shape)
	x = base_model(inputs, training=False)
	x = layers.GlobalAveragePooling2D()(x)
	x = layers.Dense(dense_units, activation="relu")(x)
	x = layers.Dropout(dropout_rate)(x)
	outputs = layers.Dense(num_classes, activation="softmax")(x)

	model = Model(inputs, outputs)
	model.compile(
		Adam(learning_rate=learning_rate),
		loss="categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model
