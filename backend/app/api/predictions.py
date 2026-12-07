
from io import BytesIO
from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Depends,
    Query
)
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models import UploadedImage, Prediction
from backend.app.services.storage_service import save_uploaded_image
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
async def upload_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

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
        logger.warning(
            "Unsupported file extension: %s",
            extension
        )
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
        logger.warning(
            "Invalid uploaded image: %s",
            error
        )
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        ) from error

    finally:
        await file.close()

    # Step 8: Run AI prediction
    logger.info(
        "Sending image to CNN prediction service"
    )

    try:
        prediction_result = predict_image(image_data)

    except ValueError as error:
        logger.warning(
            "Image prediction rejected: %s",
            error
        )
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        logger.exception(
            "Prediction service unavailable"
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction service is temporarily unavailable"
        ) from error

    # Step 9: Log successful prediction
    logger.info(
        "API prediction successful: %s",
        prediction_result["defect_code"]
    )

    # Step 10: Save image and prediction
    stored_image = None

    try:
        # Save actual image in storage/uploads/
        stored_image = save_uploaded_image(
            image_data,
            filename
        )

        # Create image database record
        image_record = UploadedImage(
            filename=stored_image["filename"],
            file_path=stored_image["file_path"],
            file_size=stored_image["file_size"],
            image_format=detected_format
        )

        db.add(image_record)
        db.flush()

        # Create prediction database record
        prediction_record = Prediction(
            image_id=image_record.id,
            defect_code=prediction_result["defect_code"],
            defect_name=prediction_result["defect_name"],
            confidence=prediction_result["confidence"]
        )

        db.add(prediction_record)

        # Commit both records together
        db.commit()

    except Exception as error:
        db.rollback()

        # Remove stored image if database transaction fails
        if stored_image:
            base_dir = Path(__file__).resolve().parents[3]
            saved_file = base_dir / stored_image["file_path"]

            try:
                if saved_file.exists():
                    saved_file.unlink()

                    logger.info(
                        "Stored image removed after database failure"
                    )

            except OSError:
                logger.exception(
                    "Failed to remove stored image: %s",
                    saved_file
                )

        logger.exception(
            "Failed to save image and prediction"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to save image and prediction"
        ) from error

    # Step 11: Refresh committed records
    try:
        db.refresh(image_record)
        db.refresh(prediction_record)

    except Exception as error:
        logger.exception(
            "Database refresh failed after successful commit. "
            "Image ID: %s, Prediction ID: %s",
            image_record.id,
            prediction_record.id
        )

        raise HTTPException(
            status_code=500,
            detail="Records saved, but response refresh failed"
        ) from error

    logger.info(
        "Image and prediction saved successfully. "
        "Image ID: %s, Prediction ID: %s",
        image_record.id,
        prediction_record.id
    )

    # Step 12: Return response
    return {
        "message": "Image uploaded and prediction completed successfully",
        "image_id": image_record.id,
        "prediction_id": prediction_record.id,
        "filename": filename,
        "size_bytes": len(image_data),
        "image_format": detected_format,
        "prediction": prediction_result,
        "status": "completed"
    }


@router.get("/history")
def get_prediction_history(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):

    try:
        # Get total prediction count
        total_records = db.query(Prediction).count()

        # Retrieve paginated history
        results = (
            db.query(UploadedImage, Prediction)
            .join(
                Prediction,
                UploadedImage.id == Prediction.image_id
            )
            .order_by(
                Prediction.created_at.desc(),
                Prediction.id.desc()
                                )
            .offset(offset)
            .limit(limit)
            .all()
        )

        history = []

        for image, prediction in results:
            history.append({
                "image_id": image.id,
                "filename": image.filename,
                "file_path": image.file_path,
                "file_size": image.file_size,
                "image_format": image.image_format,
                "prediction_id": prediction.id,
                "defect_code": prediction.defect_code,
                "defect_name": prediction.defect_name,
                "confidence": prediction.confidence,
                "created_at": prediction.created_at
            })

        return {
            "total_records": total_records,
            "limit": limit,
            "offset": offset,
            "returned_records": len(history),
            "history": history
        }

    except Exception as error:
        db.rollback()

        logger.exception(
            "Failed to retrieve prediction history"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve prediction history"
        ) from error
