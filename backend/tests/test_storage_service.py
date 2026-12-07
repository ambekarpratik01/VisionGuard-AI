
from pathlib import Path

import pytest

from backend.app.services import storage_service


def test_save_uploaded_image_success(tmp_path, monkeypatch):

    # Arrange
    base_dir = tmp_path
    upload_dir = base_dir / "storage" / "uploads"

    monkeypatch.setattr(storage_service, "BASE_DIR", base_dir)
    monkeypatch.setattr(storage_service, "UPLOAD_DIR", upload_dir)

    image_data = b"sample image content"

    # Act
    result = storage_service.save_uploaded_image(
        image_data,
        "sample.jpg"
    )

    # Assert
    saved_file = base_dir / result["file_path"]

    assert saved_file.exists()
    assert saved_file.read_bytes() == image_data
    assert result["filename"] == "sample.jpg"
    assert result["file_size"] == len(image_data)
    assert result["stored_filename"].endswith(".jpg")


def test_save_empty_image():

    with pytest.raises(ValueError):
        storage_service.save_uploaded_image(
            b"",
            "empty.jpg"
        )


def test_save_unsupported_extension():

    with pytest.raises(ValueError):
        storage_service.save_uploaded_image(
            b"sample content",
            "document.pdf"
        )

def test_save_image_write_failure(tmp_path, monkeypatch):

    upload_dir = tmp_path / "storage" / "uploads"

    monkeypatch.setattr(storage_service, "BASE_DIR", tmp_path)
    monkeypatch.setattr(storage_service, "UPLOAD_DIR", upload_dir)

    def simulate_write_failure(self, *args, **kwargs):
        raise OSError("Simulated disk write failure")

    monkeypatch.setattr(
        storage_service.Path,
        "open",
        simulate_write_failure
    )

    with pytest.raises(OSError, match="Simulated disk write failure"):
        storage_service.save_uploaded_image(
            b"sample image content",
            "sample.jpg"
        )

def test_save_image_cleanup_after_write_failure(tmp_path, monkeypatch):

    upload_dir = tmp_path / "storage" / "uploads"

    monkeypatch.setattr(storage_service, "BASE_DIR", tmp_path)
    monkeypatch.setattr(storage_service, "UPLOAD_DIR", upload_dir)

    original_open = Path.open

    def simulate_partial_write(self, mode="r", *args, **kwargs):

        if mode == "xb":
            with original_open(self, mode, *args, **kwargs):
                pass

            raise OSError("Simulated partial write failure")

        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(
        storage_service.Path,
        "open",
        simulate_partial_write
    )

    with pytest.raises(OSError, match="Simulated partial write failure"):
        storage_service.save_uploaded_image(
            b"sample image content",
            "sample.jpg"
        )

    remaining_files = list(upload_dir.iterdir())

    assert remaining_files == []

def test_save_image_cleanup_failure_is_logged(tmp_path, monkeypatch):

    upload_dir = tmp_path / "storage" / "uploads"

    monkeypatch.setattr(storage_service, "BASE_DIR", tmp_path)
    monkeypatch.setattr(storage_service, "UPLOAD_DIR", upload_dir)

    original_open = Path.open
    original_unlink = Path.unlink

    def simulate_partial_write(self, mode="r", *args, **kwargs):

        if mode == "xb":
            with original_open(self, mode, *args, **kwargs):
                pass

            raise OSError("Simulated write failure")

        return original_open(self, mode, *args, **kwargs)

    def simulate_unlink_failure(self, *args, **kwargs):
        raise OSError("Simulated cleanup failure")

    monkeypatch.setattr(
        storage_service.Path,
        "open",
        simulate_partial_write
    )

    monkeypatch.setattr(
        storage_service.Path,
        "unlink",
        simulate_unlink_failure
    )

    with pytest.raises(OSError, match="Simulated write failure"):
        storage_service.save_uploaded_image(
            b"sample image content",
            "sample.jpg"
        )

    remaining_files = list(upload_dir.iterdir())

    assert len(remaining_files) == 1
