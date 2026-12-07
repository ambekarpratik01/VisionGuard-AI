from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from io import BytesIO
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.database.session import get_db
from backend.app.models import UploadedImage, Prediction


client = TestClient(app)

SAMPLE_IMAGE = Path("sample.jpg")
def create_test_image(image_format):

    image = Image.new("RGB", (100, 100), color="gray")

    image_bytes = BytesIO()
    image.save(image_bytes, format=image_format)

    return image_bytes.getvalue()


def test_health_check():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_database_health_check_success():

    mock_db = MagicMock()
    mock_db.execute.return_value = 1

    def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    try:
        response = client.get("/health/database")

        assert response.status_code == 200
        assert response.json() == {
            "status": "healthy",
            "database": "connected"
        }

        mock_db.execute.assert_called_once()

    finally:
        app.dependency_overrides.clear()


def test_database_health_check_failure():

    mock_db = MagicMock()

    mock_db.execute.side_effect = Exception(
        "Database connection failed"
    )

    def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    try:
        response = client.get("/health/database")

        assert response.status_code == 503
        assert response.json()["detail"] == (
            "Database connection failed"
        )

        mock_db.execute.assert_called_once()

    finally:
        app.dependency_overrides.clear()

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
def test_prediction_service_value_error():

    with open(SAMPLE_IMAGE, "rb") as image_file:
        with patch(
            "backend.app.api.predictions.predict_image",
            side_effect=ValueError("Invalid image data")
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

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image data"
def test_upload_database_commit_failure(mock_db):

    with open(SAMPLE_IMAGE, "rb") as image_file:
        with patch(
            "backend.app.api.predictions.predict_image",
            return_value={
                "defect_code": "Cr",
                "defect_name": "Crazing",
                "confidence": 95.5
            }
        ), patch(
            "backend.app.api.predictions.save_uploaded_image",
            return_value={
                "filename": "sample.jpg",
                "stored_filename": "test.jpg",
                "file_path": "storage/uploads/test.jpg",
                "file_size": 1000
            }
        ), patch(
            "backend.app.api.predictions.Path"
        ) as mock_path:

            mock_path.return_value.__truediv__.return_value = (
                mock_path.return_value
            )
            mock_path.return_value.exists.return_value = True

            mock_db.commit.side_effect = Exception(
                "Database commit failed"
            )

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
        "Failed to save image and prediction"
    )

    mock_db.rollback.assert_called_once()

def test_upload_database_failure_and_cleanup_failure(mock_db):

    with patch(
        "backend.app.api.predictions.predict_image"
    ) as mock_predict:

        mock_predict.return_value = {
            "defect_code": "Cr",
            "defect_name": "Crazing",
            "confidence": 95.5
        }

        with patch(
            "backend.app.api.predictions.save_uploaded_image"
        ) as mock_save:

            mock_save.return_value = {
                "filename": "sample.png",
                "stored_filename": "sample.png",
                "file_path": "storage/uploads/sample.png",
                "file_size": 100
            }

            # Simulate database commit failure
            mock_db.commit.side_effect = Exception(
                "Database commit failed"
            )

            # Mock Path cleanup operation
            with patch(
                "backend.app.api.predictions.Path"
            ) as mock_path:

                mock_base_dir = MagicMock()
                mock_file = MagicMock()

                mock_path.return_value.resolve.return_value.parents.__getitem__.return_value = (
                    mock_base_dir
                )

                mock_base_dir.__truediv__.return_value = mock_file

                mock_file.exists.return_value = True

                # Simulate file deletion failure
                mock_file.unlink.side_effect = OSError(
                    "File deletion failed"
                )

                response = client.post(
                    "/api/v1/predictions/upload",
                    files={
                        "file": (
                            "sample.png",
                            create_test_image("PNG"),
                            "image/png"
                        )
                    }
                )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Failed to save image and prediction"
    )

    mock_db.rollback.assert_called_once()
    mock_file.unlink.assert_called_once()

def test_upload_database_refresh_failure(mock_db):

    with open(SAMPLE_IMAGE, "rb") as image_file:
        with patch(
            "backend.app.api.predictions.predict_image",
            return_value={
                "defect_code": "Cr",
                "defect_name": "Crazing",
                "confidence": 95.5
            }
        ), patch(
            "backend.app.api.predictions.save_uploaded_image",
            return_value={
                "filename": "sample.jpg",
                "stored_filename": "test.jpg",
                "file_path": "storage/uploads/test.jpg",
                "file_size": 1000
            }
        ):

            mock_db.flush.return_value = None

            mock_db.refresh.side_effect = Exception(
                "Database refresh failed"
            )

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
        "Records saved, but response refresh failed"
    )

    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
@pytest.fixture
def mock_db():

    db = MagicMock()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    yield db

    app.dependency_overrides.pop(get_db, None)


def configure_history_db(db, records, total):

    count_query = MagicMock()
    count_query.count.return_value = total

    results_query = MagicMock()
    results_query.join.return_value = results_query
    results_query.order_by.return_value = results_query
    results_query.offset.return_value = results_query
    results_query.limit.return_value = results_query
    results_query.all.return_value = records

    db.query.side_effect = [
        count_query,
        results_query
    ]

    return results_query


def test_prediction_history_success(mock_db):

    image = SimpleNamespace(
        id=34,
        filename="PS_1.jpg",
        file_path="storage/uploads/test.jpg",
        file_size=9631,
        image_format="JPEG"
    )

    prediction = SimpleNamespace(
        id=34,
        defect_code="In",
        defect_name="Inclusion",
        confidence=65.25,
        created_at=datetime.now(timezone.utc)
    )

    configure_history_db(
        mock_db,
        [(image, prediction)],
        1
    )

    response = client.get(
        "/api/v1/predictions/history"
    )

    assert response.status_code == 200
    assert response.json()["total_records"] == 1
    assert response.json()["returned_records"] == 1
    assert response.json()["history"][0]["defect_name"] == "Inclusion"


def test_prediction_history_empty(mock_db):

    configure_history_db(
        mock_db,
        [],
        0
    )

    response = client.get(
        "/api/v1/predictions/history"
    )

    assert response.status_code == 200
    assert response.json()["total_records"] == 0
    assert response.json()["history"] == []

def test_prediction_history_database_failure(mock_db):

    mock_db.query.side_effect = Exception(
        "Database query failed"
    )

    response = client.get(
        "/api/v1/predictions/history"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to retrieve prediction history"
    )

    mock_db.rollback.assert_called_once()
def test_prediction_history_pagination(mock_db):

    results_query = configure_history_db(
        mock_db,
        [],
        20
    )

    response = client.get(
        "/api/v1/predictions/history?limit=2&offset=5"
    )

    assert response.status_code == 200
    assert response.json()["limit"] == 2
    assert response.json()["offset"] == 5

    results_query.offset.assert_called_once_with(5)
    results_query.limit.assert_called_once_with(2)


def test_prediction_history_limit_one(mock_db):

    configure_history_db(
        mock_db,
        [],
        5
    )

    response = client.get(
        "/api/v1/predictions/history?limit=1"
    )

    assert response.status_code == 200
    assert response.json()["limit"] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1}
    ]
)
def test_prediction_history_invalid_parameters(params):

    response = client.get(
        "/api/v1/predictions/history",
        params=params
    )

    assert response.status_code == 422
def test_upload_unsupported_image_format():

    gif_data = create_test_image("GIF")

    response = client.post(
        "/api/v1/predictions/upload",
        files={
            "file": (
                "sample.jpg",
                gif_data,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image content"


def test_upload_extension_format_mismatch():

    png_data = create_test_image("PNG")

    response = client.post(
        "/api/v1/predictions/upload",
        files={
            "file": (
                "sample.jpg",
                png_data,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "File extension does not match image content"
    )