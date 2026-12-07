
from pathlib import Path
from uuid import uuid4

from backend.app.core.logging_config import logger


BASE_DIR = Path(__file__).resolve().parents[3]

UPLOAD_DIR = BASE_DIR / "storage" / "uploads"


def save_uploaded_image(
    image_bytes: bytes,
    original_filename: str
) -> dict:

    # Step 1: Validate image bytes
    if not image_bytes:
        raise ValueError("Cannot save an empty image")

    # Step 2: Extract original extension
    extension = Path(original_filename).suffix.lower()

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    if extension not in allowed_extensions:
        raise ValueError("Unsupported image extension")

    # Step 3: Create upload directory
    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 4: Generate unique filename
    unique_filename = f"{uuid4().hex}{extension}"

    file_path = UPLOAD_DIR / unique_filename

    try:
        # Step 5: Save image safely without overwriting
        with file_path.open("xb") as image_file:
            image_file.write(image_bytes)

        # Step 6: Generate relative path
        relative_path = file_path.relative_to(BASE_DIR)

        logger.info(
            "Image stored successfully: %s",
            unique_filename
        )

        # Step 7: Return image metadata
        return {
            "filename": original_filename,
            "stored_filename": unique_filename,
            "file_path": relative_path.as_posix(),
            "file_size": len(image_bytes)
        }

    except OSError:
        logger.exception(
            "Failed to store uploaded image: %s",
            unique_filename
        )

        # Remove partially written file if necessary
        try:
            if file_path.exists():
                file_path.unlink()
        except OSError:
            logger.exception(
                "Failed to remove incomplete image file: %s",
                file_path
            )

        raise
