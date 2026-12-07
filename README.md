# VisionGuard AI

### AI-Powered Industrial Steel Surface Defect Classification System

## Project Overview

VisionGuard AI is a deep learning-based application designed to classify industrial steel surface defects using a custom-built Convolutional Neural Network (CNN).

The system accepts an uploaded steel surface image, preprocesses it, predicts the defect category and confidence score, and stores image metadata and prediction results in PostgreSQL.

The backend is developed using FastAPI and provides REST APIs for image upload, AI prediction, prediction history, and health monitoring.

## Key Features

- Custom CNN-based classification of six steel surface defect categories.
- Image preprocessing using grayscale conversion, resizing, and normalization.
- AI prediction with confidence score.
- REST APIs using FastAPI.
- Image validation for file type, format, and size.
- Local image storage with unique filenames.
- PostgreSQL integration using SQLAlchemy.
- Storage of uploaded image metadata and prediction results.
- Prediction history with pagination.
- Database transaction handling and rollback.
- Application logging and error handling.
- API testing using Postman and Pytest.

## Supported Defect Classes

| Code | Defect Name     |
| ---- | --------------- |
| Cr   | Crazing         |
| In   | Inclusion       |
| PS   | Pitted Surface  |
| Pa   | Patches         |
| RS   | Rolled-in Scale |
| Sc   | Scratches       |

## Technology Stack

| Category             | Technologies      |
| -------------------- | ----------------- |
| Programming Language | Python 3.12       |
| Deep Learning        | TensorFlow, Keras |
| Image Processing     | Pillow, NumPy     |
| Machine Learning     | Scikit-learn      |
| Backend Framework    | FastAPI           |
| Database             | PostgreSQL        |
| ORM                  | SQLAlchemy        |
| Database Driver      | Psycopg           |
| Configuration        | python-dotenv     |
| ASGI Server          | Uvicorn           |
| API Testing          | Postman           |
| Automated Testing    | Pytest            |
| Version Control      | Git, GitHub       |

## Dataset Information

This project uses the NEU-CLS steel surface defect dataset from Northeastern University.

- Total Images: 1,800
- Number of Classes: 6
- Images per Class: 300
- Original Image Size: 200 × 200 pixels
- Image Type: Grayscale

### Dataset Split

| Dataset    |    Images |
| ---------- | --------: |
| Training   |     1,260 |
| Validation |       270 |
| Testing    |       270 |
| **Total**  | **1,800** |

## CNN Model Architecture

VisionGuard AI uses a custom-built Convolutional Neural Network developed using TensorFlow and Keras.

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

The L2-regularized CNN model achieved the following results on the test dataset:

| Metric              |    Result |
| ------------------- | --------: |
| Test Accuracy       |    88.52% |
| Test Loss           |    0.3439 |
| Correct Predictions | 239 / 270 |

Performance may vary on real-world industrial images. Confidence scores represent model output probabilities and are not guaranteed certainty.

## Backend API

The backend uses FastAPI to provide REST APIs for image upload, prediction, history retrieval, and health monitoring.

### Available Endpoints

| Method | Endpoint                      | Description                          |
| ------ | ----------------------------- | ------------------------------------ |
| GET    | `/`                           | API welcome message                  |
| GET    | `/health`                     | API health status                    |
| GET    | `/health/database`            | Database connectivity status         |
| POST   | `/api/v1/predictions/upload`  | Upload image and generate prediction |
| GET    | `/api/v1/predictions/history` | Retrieve prediction history          |

### Image Upload API

**Endpoint:** `POST /api/v1/predictions/upload`

- Content-Type: `multipart/form-data`
- Parameter: `file`
- Supported formats: JPG, JPEG, PNG
- Maximum file size: 5 MB

The API validates the uploaded image, generates a CNN prediction, stores the image locally, and saves image metadata and prediction results in PostgreSQL.

### Prediction History API

**Endpoint:** `GET /api/v1/predictions/history`

Supports pagination through query parameters:

- `limit`: Number of records (default 10, maximum 100)
- `offset`: Number of records to skip (default 0)

Returns image details, predicted defect information, confidence score, and prediction timestamp.

### Database Design

The project uses PostgreSQL with SQLAlchemy ORM.

| Table             | Purpose                                             |
| ----------------- | --------------------------------------------------- |
| `uploaded_images` | Stores uploaded image metadata                      |
| `predictions`     | Stores prediction results linked to uploaded images |

Each uploaded image has one associated prediction.

### Image Storage

Uploaded images are stored locally in:

`storage/uploads/`

Unique filenames are generated to avoid filename conflicts. Image files are excluded from Git tracking.

### Error Handling

| Scenario                            | HTTP Status |
| ----------------------------------- | ----------: |
| Unsupported file extension          |         400 |
| Empty file                          |         400 |
| Invalid image content               |         400 |
| Extension and image format mismatch |         400 |
| File size exceeds 5 MB              |         413 |
| Prediction service failure          |         500 |
| Database health check failure       |         503 |
| Database save failure               |         500 |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ambekarpratik01/VisionGuard-AI.git
cd VisionGuard-AI
```

### 2. Create Virtual Environment

```powershell
py -3.12 -m venv venv
```

### 3. Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Configure PostgreSQL

Install PostgreSQL and create a database named:

`visionguard_db`

Create a `.env` file in the project root:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=visionguard_db
DB_USER=postgres
DB_PASSWORD=your_local_database_password
```

Replace the password with your local PostgreSQL password. Do not commit `.env` to GitHub.

### 6. Initialize Database Tables

```powershell
python -m backend.app.database.init_db
```

### 7. Configure the CNN Model

Place the trained model at:

`ai_model/saved_models/visionguard_cnn_l2.keras`

The dataset and trained model are not included in this repository.

### 8. Run FastAPI Server

```powershell
python -m uvicorn backend.app.main:app --reload
```

### 9. Access the API

- API Base URL: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- API Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Database Health: [http://127.0.0.1:8000/health/database](http://127.0.0.1:8000/health/database)

## Automated Testing

Run the backend test suite:

```powershell
python -m pytest --cov=backend.app --cov-report=term-missing -v
```

The current test suite contains 39 passing tests, with 98% backend application code coverage in the latest regression run.

## Project Structure

```text
VisionGuard-AI/
│
├── ai_model/
│   ├── dataset/
│   ├── evaluation/
│   ├── notebooks/
│   ├── preprocessing/
│   ├── saved_models/
│   ├── training/
│   ├── prediction.py
│   └── test_prediction_service.py
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── predictions.py
│   │   ├── core/
│   │   │   └── logging_config.py
│   │   ├── database/
│   │   │   ├── connection.py
│   │   │   ├── session.py
│   │   │   └── init_db.py
│   │   ├── models/
│   │   │   ├── uploaded_image.py
│   │   │   └── prediction.py
│   │   ├── services/
│   │   │   ├── prediction_service.py
│   │   │   └── storage_service.py
│   │   └── main.py
│   │
│   └── tests/
│       ├── test_predictions_api.py
│       ├── test_database_integration.py
│       └── test_storage_service.py
│
├── storage/
│   └── uploads/
│
├── logs/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Limitations

- The model is trained on the NEU-CLS dataset and may not generalize to every real-world industrial environment.
- The system performs image-level classification, not defect localization or object detection.
- Prediction confidence is not calibrated.
- Uploaded images are stored locally rather than in cloud object storage.
- The trained model and dataset must be obtained separately to run predictions.

## Future Enhancements

- Docker containerization.
- Model monitoring and version management.
- Defect localization and object detection.
- Improved model evaluation using real-world industrial images.
- Cloud-based image storage and deployment.
- Prediction performance monitoring.

## Dataset and Model Setup

The NEU-CLS dataset and trained CNN model are not included in this repository.

To run the prediction API:

1. Obtain the NEU-CLS dataset from the official dataset source.
2. Place the dataset in `ai_model/dataset/NEU-CLS/`.
3. Prepare the dataset using the project's preprocessing and training scripts.
4. Obtain or train the L2-regularized CNN model.
5. Place the trained model at `ai_model/saved_models/visionguard_cnn_l2.keras`.
6. Configure PostgreSQL and the `.env` file.
7. Initialize database tables and start the FastAPI server.

**Note:** The prediction service requires the trained model file and PostgreSQL database to be available.
