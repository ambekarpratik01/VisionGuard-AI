
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from backend.app.core.logging_config import logger

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    BASE_DIR
    / "ai_model"
    / "saved_models"
    / "visionguard_cnn_l2.keras"
)

CLASS_NAMES = ["Cr", "In", "PS", "Pa", "RS", "Sc"]
CLASS_DETAILS = {
    "Cr": "Crazing",
    "In": "Inclusion",
    "PS": "Pitted Surface",
    "Pa": "Patches",
    "RS": "Rolled-in Scale",
    "Sc": "Scratches"
}

# Load model only once when this module is imported
# Load model safely
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    logger.info("VisionGuard CNN model loaded successfully")

except Exception as error:
    raise RuntimeError(
        f"Failed to load VisionGuard CNN model: {error}"
    ) from error



def predict_image(image_bytes: bytes):

    # Step 1: Validate and open uploaded image
    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:

            # Convert to grayscale
            image = uploaded_image.convert("L")

            # Resize image to 200x200
            image = image.resize((200, 200))

    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError(
            "Invalid image data. Please upload a valid image."
        ) from error

    # Step 2: Convert image into NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Step 3: Normalize pixel values (0 to 1)
    image_array = image_array / 255.0

    # Step 4: Add channel dimension
    image_array = np.expand_dims(image_array, axis=-1)

    # Step 5: Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Step 6: Run CNN prediction safely
    logger.info("CNN prediction started")

    try:
        predictions = model.predict(image_array, verbose=0)

    except Exception as error:
        logger.exception("CNN prediction failed")
        raise RuntimeError(
            "CNN model prediction failed."
        ) from error
    # Step 7: Validate model output
    if (
        predictions.ndim != 2
        or predictions.shape[0] != 1
        or predictions.shape[1] != len(CLASS_NAMES)
    ):
        raise RuntimeError("Unexpected CNN model output.")
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError(
        "CNN model returned invalid prediction values."
    )

    if np.any(predictions < 0) or np.any(predictions > 1):
        raise RuntimeError(
        "CNN model returned probabilities outside the valid range."
    )
    # Step 8: Get predicted class
    predicted_index = int(np.argmax(predictions[0]))
    predicted_class = CLASS_NAMES[predicted_index]

    # Step 9: Get confidence
    confidence = float(predictions[0][predicted_index]) * 100
    logger.info(
        "Prediction completed: %s | Confidence: %.2f%%",
         predicted_class,
         confidence
)

    return {
                  "defect_code": predicted_class,
                  "defect_name": CLASS_DETAILS[predicted_class],
                 "confidence": round(confidence, 2)
    }

 