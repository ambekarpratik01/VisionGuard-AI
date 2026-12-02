
# VisionGuard AI

### AI-Powered Industrial Steel Surface Defect Classification System

## Project Overview

VisionGuard AI is a deep learning-based application designed to classify industrial steel surface defects using a custom-built Convolutional Neural Network (CNN).

The system accepts an uploaded steel surface image, preprocesses it, and predicts the defect category along with a confidence score.

It uses a custom CNN model trained on the NEU-CLS steel surface defect dataset and provides predictions through a FastAPI REST API.

## Problem Statement

Manual inspection of steel surfaces can be time-consuming and may lead to inconsistent defect identification.

VisionGuard AI aims to support automated steel surface defect classification using deep learning, helping improve the speed and consistency of the inspection process.

## Key Features

- Automated steel surface defect classification using a custom CNN.
- Supports six different categories of steel surface defects.
- Image preprocessing using grayscale conversion, resizing, and normalization.
- Prediction confidence score for each uploaded image.
- REST API developed using FastAPI.
- Image validation for file type, format, and size.
- Error handling for invalid uploads and prediction failures.
- API testing using Postman and Pytest.

## Supported Defect Classes

| Code | Defect Name |
|------|-------------|
| Cr | Crazing |
| In | Inclusion |
| PS | Pitted Surface |
| Pa | Patches |
| RS | Rolled-in Scale |
| Sc | Scratches |

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python 3.12 |
| Deep Learning | TensorFlow, Keras |
| Image Processing | Pillow, NumPy |
| Machine Learning | Scikit-learn |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| API Testing | Postman |
| Automated Testing | Pytest |
| Version Control | Git, GitHub |

## Dataset Information

This project uses the NEU-CLS (Northeastern University) steel surface defect dataset.

- Total Images: 1,800
- Number of Classes: 6
- Images per Class: 300
- Original Image Size: 200 × 200 pixels
- Image Type: Grayscale

### Dataset Split

| Dataset | Images |
|---------|--------|
| Training | 1,260 |
| Validation | 270 |
| Testing | 270 |
| **Total** | **1,800** |

The dataset is divided into training, validation, and testing sets to train and evaluate the CNN classification model.

## CNN Model Architecture

VisionGuard AI uses a custom-built Convolutional Neural Network (CNN) developed using TensorFlow and Keras.

### Model Workflow

1. Input Image (200 × 200)
2. Grayscale Conversion
3. Image Normalization
4. Convolutional Layers
5. Max Pooling Layers
6. Global Average Pooling
7. Fully Connected Dense Layer
8. Softmax Output Layer
9. Predicted Defect Class

### Model Configuration

- Input Shape: 200 × 200 × 1
- Convolutional Layers: 3
- Filters: 32, 64, 128
- Activation Function: ReLU
- Pooling: MaxPooling2D
- Regularization: L2
- Dropout: 0.3
- Output Classes: 6
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy

## Model Performance

The custom CNN model with L2 regularization achieved the following results on the test dataset:

| Metric | Result |
|--------|--------|
| Test Accuracy | 88.52% |
| Test Loss | 0.3439 |
| Correct Predictions | 239 / 270 |

### Evaluation Notes

- The model was evaluated using a separate test split.
- Confusion matrix and classification metrics were used for evaluation.
- Performance may vary on real-world industrial images.
- Confidence scores represent model output probabilities and are not guaranteed certainty.

## Backend API

The backend is developed using FastAPI to provide REST API endpoints for image-based defect prediction.

### Available Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API welcome message |
| GET | `/health` | Check API health status |
| POST | `/api/v1/predictions/upload` | Upload image and predict defect |

### Image Upload API

**Endpoint:**
`POST /api/v1/predictions/upload`

**Request:**
- Content-Type: `multipart/form-data`
- Parameter: `file`
- Supported formats: JPG, JPEG, PNG
- Maximum file size: 5 MB

### Successful Response Example

```json
{
  "message": "Image uploaded and prediction completed successfully",
  "filename": "sample.jpg",
  "size_bytes": 171676,
  "image_format": "JPEG",
  "prediction": {
    "defect_code": "Pa",
    "defect_name": "Patches",
    "confidence": 99.23
  },
  "status": "completed"
}
```

### Error Handling

| Scenario | HTTP Status |
|----------|-------------|
| Unsupported file extension | 400 |
| Empty file | 400 |
| Invalid image content | 400 |
| Extension and image format mismatch | 400 |
| File size exceeds 5 MB | 413 |
| Prediction service failure | 500 |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ambekarpratik01/VisionGuard-AI.git
```

### 2. Navigate to Project Directory

```bash
cd VisionGuard-AI
```

### 3. Create Virtual Environment

```bash
py -3.12 -m venv venv
```

### 4. Activate Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run FastAPI Server

```bash
python -m uvicorn backend.app.main:app --reload
```

### 7. Access the Application

- API Base URL: http://127.0.0.1:8000
- Swagger Documentation: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/health

### 8. Run Automated Tests

```bash
python -m pytest backend/tests/ -v
```

## Project Structure

```text
VisionGuard-AI/
│
├── ai_model/
│   ├── dataset/
│   ├── evaluation/
│   ├── notebooks/
│   ├── preprocessing/
│   ├── training/
│   ├── saved_models/
│   ├── prediction.py
│   └── test_prediction_service.py
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   │
│   └── tests/
│
├── docs/
├── frontend/
├── postman/
├── requirements.txt
├── .gitignore
└── README.md
```

## Advantages

- Automates classification of six steel surface defect categories.
- Uses a custom-built CNN instead of relying on a pre-trained classification model.
- Provides predictions through a REST API.
- Validates uploaded image formats and file sizes.
- Includes API error handling and automated tests.
- Uses Git and GitHub for version control and project management.

## Current Limitations

- The model is trained on the NEU-CLS dataset and may not generalize to every real-world industrial environment.
- The current system performs image-level classification, not defect localization or object detection.
- Prediction confidence is not calibrated.
- PostgreSQL database integration is not implemented yet.
- User authentication and prediction history are not implemented yet.
- The trained model and dataset are excluded from the Git repository and must be obtained separately to run predictions.

## Future Enhancements

- PostgreSQL database integration.
- JWT-based user authentication.
- Prediction history and image storage.
- Streamlit-based user interface.
- Docker containerization.
- Model monitoring and version management.
- Defect localization and object detection.
- Improved model evaluation on real-world industrial images.

## Dataset and Model Setup

The NEU-CLS dataset and trained CNN model are not included in this repository.

To run the prediction API:

1. Download the NEU-CLS dataset from the official dataset source.
2. Place the dataset in `ai_model/dataset/NEU-CLS/`.
3. Prepare the dataset using the project's preprocessing and training scripts.
4. Obtain or train the L2-regularized CNN model.
5. Place the trained model at:

   `ai_model/saved_models/visionguard_cnn_l2.keras`

6. Start the FastAPI server.

**Note:** The prediction service requires the trained model file to be available at the configured model path.
