
from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping

from ai_model.dataset.prepare_data import load_dataset
from ai_model.training.cnn_model_augmented import (
    build_augmented_cnn_model
)


# Step 1: Load data
print("Loading dataset...")

X_train, y_train = load_dataset("train")
X_val, y_val = load_dataset("validation")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)


# Step 2: Build model
model = build_augmented_cnn_model()


# Step 3: Compile
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Step 4: Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)


# Step 5: Train
print("\nStarting Augmented CNN Training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=16,
    callbacks=[early_stopping]
)


# Step 6: Save improved model separately
model_path = Path(
    "ai_model/saved_models/visionguard_cnn_augmented.keras"
)

model_path.parent.mkdir(parents=True, exist_ok=True)

model.save(model_path)

print("\n===== Augmented Training Results =====")

for epoch in range(len(history.history["accuracy"])):
    print(
        f"Epoch {epoch + 1}: "
        f"Accuracy = {history.history['accuracy'][epoch]:.4f}, "
        f"Val Accuracy = {history.history['val_accuracy'][epoch]:.4f}, "
        f"Loss = {history.history['loss'][epoch]:.4f}, "
        f"Val Loss = {history.history['val_loss'][epoch]:.4f}"
    )

print("\nAugmented model saved at:", model_path)
