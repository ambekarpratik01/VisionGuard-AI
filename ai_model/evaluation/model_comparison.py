
import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report

from ai_model.dataset.prepare_data import load_dataset, label_encoder


# Load untouched test dataset
X_test, y_test = load_dataset("test")

models_to_compare = {
    "Baseline CNN": "ai_model/saved_models/visionguard_cnn.keras",
    "Augmented CNN": "ai_model/saved_models/visionguard_cnn_augmented.keras"
}

for model_name, model_path in models_to_compare.items():

    print(f"\n===== {model_name} =====")

    model = tf.keras.models.load_model(model_path)

    test_loss, test_accuracy = model.evaluate(
        X_test, y_test, verbose=0
    )

    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
    print("Test Loss:", round(test_loss, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )
