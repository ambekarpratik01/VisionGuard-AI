
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.api.predictions import router as predictions_router
from backend.app.database.session import get_db


app = FastAPI(
    title="VisionGuard AI API",
    description="AI-powered Industrial Surface Defect Detection System",
    version="1.0.0"
)

app.include_router(predictions_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to VisionGuard AI API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "VisionGuard AI",
        "version": "1.0.0"
    }


@app.get("/health/database")
def database_health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected"
        }

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed"
        ) from error
