from fastapi.testclient import TestClient
from backend.app.main import app
from pathlib import Path
from unittest.mock import patch
client = TestClient(app)

SAMPLE_IMAGE = Path("sample.jpg")
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_check():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
def test_upload_valid_image():

    with open(SAMPLE_IMAGE, "rb") as image_file:
        response = client.post(
            "/api/v1/predictions/upload",
            files={"file": ("sample.jpg", image_file, "image/jpeg")}
        )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["prediction"]["defect_code"] in [
        "Cr", "In", "PS", "Pa", "RS", "Sc"
    ]


def test_upload_empty_image():

    response = client.post(
        "/api/v1/predictions/upload",
        files={"file": ("empty.jpg", b"", "image/jpeg")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty"
def test_upload_pdf_file():

    response = client.post(
        "/api/v1/predictions/upload",
        files={
            "file": (
                "document.pdf",
                b"%PDF-1.4 fake pdf content",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only JPG, JPEG and PNG images are allowed"
    )
def test_upload_large_image():

    large_file = b"x" * (6 * 1024 * 1024)

    response = client.post(
        "/api/v1/predictions/upload",
        files={
            "file": (
                "large.jpg",
                large_file,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Image size must not exceed 5 MB"
    )

def test_upload_fake_image():
    response = client.post(
        "/api/v1/predictions/upload",
        files={
            "file": (
                "fake.jpg",
                b"This is not a real image",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Uploaded file is not a valid image"
    )

def test_prediction_service_failure():

    with open(SAMPLE_IMAGE, "rb") as image_file:
        with patch(
            "backend.app.api.predictions.predict_image",
            side_effect=RuntimeError("Simulated CNN failure")
        ):
            response = client.post(
                "/api/v1/predictions/upload",
                files={
                    "file": (
                        "sample.jpg",
                        image_file,
                        "image/jpeg"
                    )
                }
            )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Prediction service is temporarily unavailable"
    )
