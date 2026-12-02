
import tensorflow as tf
from tensorflow.keras import layers, models


def build_augmented_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(200, 200, 1)),

        # Data Augmentation
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.03),
        layers.RandomZoom(0.08),

        # CNN Feature Extraction
        layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            128, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Classification
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(6, activation="softmax")
    ])

    return model


if __name__ == "__main__":
    model = build_augmented_cnn_model()
    model.summary()
