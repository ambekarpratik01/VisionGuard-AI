from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from backend.app.services.prediction_service import predict_image

router = APIRouter(
    prefix="/api/v1/predictions",
    tags=["Predictions"]
)


# Allowed image extensions
ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}

# Maximum file size: 5 MB
MAX_FILE_SIZE = 5 * 1024 * 1024

# Extension and actual image format mapping
ALLOWED_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG"
}


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    # Step 1: Get filename
    filename = file.filename or ""

    # Step 2: Extract file extension
    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
        if "." in filename else ""
    )

    # Step 3: Validate file extension
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    # Step 4: Read image data
    image_data = await file.read()

    # Step 5: Check empty file
    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    # Step 6: Check file size
    if len(image_data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB"
        )

    # Step 7: Validate actual image content
    try:

        image = Image.open(BytesIO(image_data))

        # Get actual image format before verification
        detected_format = image.format

        # Check actual image format
        if detected_format not in {"JPEG", "PNG"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid image content"
            )

        # Check extension matches actual image format
        expected_format = ALLOWED_FORMATS[extension]

        if detected_format != expected_format:
            raise HTTPException(
                status_code=400,
                detail="File extension does not match image content"
            )

        # Verify image integrity
        image.verify()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )

    finally:
        await file.close()

  
    
    # Step 8: Run AI prediction
    try:
        prediction_result = predict_image(image_data)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction service is temporarily unavailable"
        ) from error

    # Step 9: Return prediction response
    return {
        "message": "Image uploaded and prediction completed successfully",
        "filename": filename,
        "size_bytes": len(image_data),
        "image_format": detected_format,
        "prediction": prediction_result,
        "status": "completed"
    }
