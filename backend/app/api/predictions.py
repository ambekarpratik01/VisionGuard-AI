
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from backend.app.services.prediction_service import predict_image
from backend.app.core.logging_config import logger

router = APIRouter(
    prefix="/api/v1/predictions",
    tags=["Predictions"]
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG"
}


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    logger.info("Image upload request received")

    # Step 1: Get filename
    filename = file.filename or ""

    # Step 2: Extract extension
    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
        if "." in filename else ""
    )

    # Step 3: Validate extension
    if extension not in ALLOWED_EXTENSIONS:
        logger.warning("Unsupported file extension: %s", extension)
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    # Step 4: Read image
    image_data = await file.read()

    # Step 5: Check empty file
    if not image_data:
        logger.warning("Uploaded file is empty")
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    # Step 6: Check file size
    if len(image_data) > MAX_FILE_SIZE:
        logger.warning(
            "Uploaded file exceeds maximum size: %s bytes",
            len(image_data)
        )
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB"
        )

    # Step 7: Validate image content
    try:
        image = Image.open(BytesIO(image_data))
        detected_format = image.format

        if detected_format not in {"JPEG", "PNG"}:
            logger.warning("Invalid image content detected")
            raise HTTPException(
                status_code=400,
                detail="Invalid image content"
            )

        expected_format = ALLOWED_FORMATS[extension]

        if detected_format != expected_format:
            logger.warning(
                "Image format mismatch: extension=%s, actual=%s",
                extension,
                detected_format
            )
            raise HTTPException(
                status_code=400,
                detail="File extension does not match image content"
            )

        image.verify()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as error:
        logger.warning("Invalid uploaded image: %s", error)
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        ) from error

    finally:
        await file.close()

    # Step 8: Run AI prediction
    logger.info("Sending image to CNN prediction service")

    try:
        prediction_result = predict_image(image_data)

    except ValueError as error:
        logger.warning("Image prediction rejected: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        logger.exception("Prediction service unavailable")
        raise HTTPException(
            status_code=500,
            detail="Prediction service is temporarily unavailable"
        ) from error

    # Step 9: Log successful prediction
    logger.info(
        "API prediction successful: %s",
        prediction_result["defect_code"]
    )

    # Step 10: Return response
    return {
        "message": "Image uploaded and prediction completed successfully",
        "filename": filename,
        "size_bytes": len(image_data),
        "image_format": detected_format,
        "prediction": prediction_result,
        "status": "completed"
    }
