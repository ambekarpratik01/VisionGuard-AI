from fastapi import FastAPI
from backend.app.api.predictions import router as predictions_router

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