"""Parameterized from-scratch CNN builder for the traffic sign classifier.

Layer count, filter widths, and batch norm are exposed as arguments so the
same builder can be swept over in ablation.py rather than hand-copied per
variant.
"""

from keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from keras.models import Sequential
from keras.optimizers import Adam


def build_model(
	input_shape=(32, 32, 1),
	num_classes=43,
	num_conv_blocks=2,
	base_filters=60,
	dense_units=500,
	use_batchnorm=True,
	dropout_rate=0.5,
	learning_rate=0.001,
):
	# 'same' padding (rather than the original 'valid') so num_conv_blocks
	# can vary without the spatial dimensions running out on a 32x32 input.
	model = Sequential()
	filters = base_filters
	for block in range(num_conv_blocks):
		kernel_size = (5, 5) if block == 0 else (3, 3)
		layer_kwargs = {"activation": "relu", "padding": "same"}
		if block == 0:
			layer_kwargs["input_shape"] = input_shape

		model.add(Conv2D(filters, kernel_size, **layer_kwargs))
		if use_batchnorm:
			model.add(BatchNormalization())
		model.add(Conv2D(filters, kernel_size, activation="relu", padding="same"))
		if use_batchnorm:
			model.add(BatchNormalization())
		model.add(MaxPooling2D(pool_size=(2, 2)))
		filters = max(filters // 2, 16)

	model.add(Dropout(dropout_rate))
	model.add(Flatten())
	model.add(Dense(dense_units, activation="relu"))
	if use_batchnorm:
		model.add(BatchNormalization())
	model.add(Dropout(dropout_rate))
	model.add(Dense(num_classes, activation="softmax"))

	model.compile(
		Adam(learning_rate=learning_rate),
		loss="categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model
