
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_l2_cnn_model():

    l2_regularizer = regularizers.l2(0.0001)

    model = models.Sequential([

        layers.Input(shape=(200, 200, 1)),

        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2_regularizer
        ),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2_regularizer
        ),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            128,
            kernel_size=(3, 3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2_regularizer
        ),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),

        layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=l2_regularizer
        ),

        layers.Dropout(0.3),

        layers.Dense(6, activation="softmax")
    ])

    return model


if __name__ == "__main__":
    model = build_l2_cnn_model()
    model.summary()
