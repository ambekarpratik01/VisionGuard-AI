from PIL import Image
import numpy as np


IMAGE_SIZE = (200, 200)


def preprocess_image(image_path):
    """
    Prepare an image for the VisionGuard AI CNN model.
    """

    # Step 1: Open image
    image = Image.open(image_path)

    # Step 2: Convert image to RGB
    image = image.convert("RGB")

    # Step 3: Resize image
    image = image.resize(IMAGE_SIZE)

    # Step 4: Convert image into NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Step 5: Normalize pixel values (0-255 to 0-1)
    image_array = image_array / 255.0

    # Step 6: Add batch dimension for CNN
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


if __name__ == "__main__":

    image_path = "sample.jpg"

    processed_image = preprocess_image(image_path)

    print("Image preprocessing successful!")
    print("Shape:", processed_image.shape)
    print("Minimum pixel value:", processed_image.min())
    print("Maximum pixel value:", processed_image.max())
    print("Data type:", processed_image.dtype)