
import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model():

    model = models.Sequential([

        # Input image: 200x200 grayscale
        layers.Input(shape=(200, 200, 1)),

        # First convolution block
        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        layers.Conv2D(
            128,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Reduce feature maps
        layers.GlobalAveragePooling2D(),

        # Classification layer
        layers.Dense(64, activation="relu"),

        # Reduce overfitting
        layers.Dropout(0.3),

        # Six defect categories
        layers.Dense(6, activation="softmax")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn_model()

    model.summary()
