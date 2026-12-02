
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from ai_model.dataset.prepare_data import load_dataset

# Load unseen test dataset
X_test, y_test = load_dataset("test")

# Load trained L2 model
model = tf.keras.models.load_model(
    "ai_model/saved_models/visionguard_cnn_l2.keras"
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n===== L2 CNN Test Evaluation =====")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

# Predict classes
predictions = model.predict(X_test)
y_pred = predictions.argmax(axis=1)

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cr", "In", "PS", "Pa", "RS", "Sc"]
    )
)

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
