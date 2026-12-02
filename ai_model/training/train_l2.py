
from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping

from ai_model.dataset.prepare_data import load_dataset
from ai_model.training.cnn_model_l2 import build_l2_cnn_model


# Step 1: Load dataset
print("Loading dataset...")

X_train, y_train = load_dataset("train")
X_val, y_val = load_dataset("validation")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)


# Step 2: Build L2 CNN
model = build_l2_cnn_model()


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
print("\nStarting L2 Regularized CNN Training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16,
    callbacks=[early_stopping]
)


# Step 6: Save model
model_path = Path(
    "ai_model/saved_models/visionguard_cnn_l2.keras"
)

model_path.parent.mkdir(parents=True, exist_ok=True)

model.save(model_path)


# Step 7: Display training results
print("\n===== L2 Training Results =====")

for epoch in range(len(history.history["accuracy"])):

    print(
        f"Epoch {epoch + 1}: "
        f"Accuracy = {history.history['accuracy'][epoch]:.4f}, "
        f"Val Accuracy = {history.history['val_accuracy'][epoch]:.4f}, "
        f"Loss = {history.history['loss'][epoch]:.4f}, "
        f"Val Loss = {history.history['val_loss'][epoch]:.4f}"
    )

print("\nL2 Model saved at:", model_path)
