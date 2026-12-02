
import tensorflow as tf

from ai_model.dataset.prepare_data import load_dataset

X_val, y_val = load_dataset("validation")

models = {
    "Baseline CNN": "ai_model/saved_models/visionguard_cnn.keras",
    "L2 CNN": "ai_model/saved_models/visionguard_cnn_l2.keras"
}

for name, path in models.items():

    model = tf.keras.models.load_model(path)

    loss, accuracy = model.evaluate(
        X_val, y_val, verbose=0
    )

    print(f"\n{name}")
    print("Validation Accuracy:", round(accuracy * 100, 2), "%")
    print("Validation Loss:", round(loss, 4))
