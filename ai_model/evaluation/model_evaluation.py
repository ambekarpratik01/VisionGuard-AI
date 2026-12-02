
import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix

from ai_model.dataset.prepare_data import load_dataset, label_encoder


# Step 1: Load test dataset
print("Loading test dataset...")

X_test, y_test = load_dataset("test")

print("Test images:", X_test.shape)


# Step 2: Load trained CNN model
model = tf.keras.models.load_model(
    "ai_model/saved_models/visionguard_cnn.keras"
)


# Step 3: Evaluate model
print("\n===== Test Evaluation =====")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))


# Step 4: Generate predictions
predictions = model.predict(X_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)


# Step 5: Classification report
print("\n===== Classification Report =====")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# Step 6: Confusion matrix
print("\n===== Confusion Matrix =====")

print(
    confusion_matrix(y_test, y_pred)
)
