
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ai_model/saved_models/visionguard_cnn_l2.keras"

CLASS_NAMES = ["Cr", "In", "PS", "Pa", "RS", "Sc"]

def predict_defect(image_path):

    # Load trained model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Open image
    image = Image.open(image_path)

    # Convert to grayscale
    image = image.convert("L")

    # Resize to 200x200
    image = image.resize((200, 200))

    # Convert image into NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add channel and batch dimensions
    image_array = np.expand_dims(image_array, axis=-1)
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(predictions[0][predicted_index]) * 100

    return {
        "defect": predicted_class,
        "confidence": round(confidence, 2)
    }


if __name__ == "__main__":
    result = predict_defect("sample.jpg")
    print("Prediction Result:", result)
