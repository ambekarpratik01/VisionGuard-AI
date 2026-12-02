
from pathlib import Path
import tensorflow as tf

from ai_model.dataset.prepare_data import load_dataset
from ai_model.training.cnn_model import build_cnn_model


# 1. Configuration
EPOCHS = 10
BATCH_SIZE = 16

MODEL_DIR = Path("ai_model/saved_models")
MODEL_PATH = MODEL_DIR / "visionguard_cnn.keras"


# 2. Load dataset
print("\nLoading training dataset...")

X_train, y_train = load_dataset("train")
X_val, y_val = load_dataset("validation")

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation images:", X_val.shape)
print("Validation labels:", y_val.shape)


# 3. Build CNN model
print("\nBuilding CNN model...")

model = build_cnn_model()


# 4. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel compiled successfully!")


# 5. Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# 6. Train model
print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)


# 7. Save trained model
MODEL_DIR.mkdir(parents=True, exist_ok=True)
print("\n===== Training Results =====")

for epoch in range(len(history.history["accuracy"])):
    print(
        f"Epoch {epoch + 1}: "
        f"Accuracy = {history.history['accuracy'][epoch]:.4f}, "
        f"Val Accuracy = {history.history['val_accuracy'][epoch]:.4f}, "
        f"Loss = {history.history['loss'][epoch]:.4f}, "
        f"Val Loss = {history.history['val_loss'][epoch]:.4f}"
    )
model.save(MODEL_PATH)

print("\nTraining completed!")
print("Model saved at:", MODEL_PATH)
