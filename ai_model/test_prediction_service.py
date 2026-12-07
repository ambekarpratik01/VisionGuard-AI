
import io
import numpy as np
import pytest
from PIL import Image

from unittest.mock import patch

from backend.app.services.prediction_service import predict_image


def create_test_image():
    """Create a valid in-memory grayscale test image."""
    image = Image.new("RGB", (200, 200), color="gray")

    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")

    return image_bytes.getvalue()


def test_predict_image_success():

    image_bytes = create_test_image()

    result = predict_image(image_bytes)

    assert "defect_code" in result
    assert "defect_name" in result
    assert "confidence" in result

    assert result["defect_code"] in [
        "Cr", "In", "PS", "Pa", "RS", "Sc"
    ]

    assert isinstance(result["defect_name"], str)
    assert 0 <= result["confidence"] <= 100


def test_predict_image_invalid_data():

    with pytest.raises(ValueError):
        predict_image(b"this is not an image")


def test_predict_image_empty_data():

    with pytest.raises(ValueError):
        predict_image(b"")


def test_predict_image_model_failure():

    image_bytes = create_test_image()

    with patch(
        "backend.app.services.prediction_service.model.predict",
        side_effect=Exception("Model failure")
    ):

        with pytest.raises(RuntimeError):
            predict_image(image_bytes)


def test_predict_image_invalid_model_output():

    image_bytes = create_test_image()

    with patch(
        "backend.app.services.prediction_service.model.predict",
        return_value=np.array([[0.1, 0.2]])
    ):

        with pytest.raises(RuntimeError):
            predict_image(image_bytes)

def test_predict_image_non_finite_output():

    image_bytes = create_test_image()

    invalid_predictions = np.array([
        [np.nan, 0.2, 0.3, 0.1, 0.2, 0.1]
    ])

    with patch(
        "backend.app.services.prediction_service.model.predict",
        return_value=invalid_predictions
    ):

        with pytest.raises(
            RuntimeError,
            match="invalid prediction values"
        ):
            predict_image(image_bytes)


def test_predict_image_probability_out_of_range():

    image_bytes = create_test_image()

    invalid_predictions = np.array([
        [1.5, 0.2, 0.3, 0.1, 0.2, 0.1]
    ])

    with patch(
        "backend.app.services.prediction_service.model.predict",
        return_value=invalid_predictions
    ):

        with pytest.raises(
            RuntimeError,
            match="outside the valid range"
        ):
            predict_image(image_bytes)
