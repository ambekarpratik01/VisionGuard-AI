
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.database.connection import engine
from backend.app.models import UploadedImage, Prediction


@pytest.fixture
def db():
    connection = engine.connect()
    transaction = connection.begin()

    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint"
    )

    try:
        yield session

    finally:
        session.close()
        transaction.rollback()
        connection.close()


def create_test_image(db):

    unique_name = f"db_test_{uuid.uuid4().hex}.jpg"

    image = UploadedImage(
        filename=unique_name,
        file_path=f"storage/uploads/{unique_name}",
        file_size=12345,
        image_format="JPEG"
    )

    db.add(image)
    db.flush()

    return image


def test_image_prediction_database_relationship(db):

    image = create_test_image(db)

    prediction = Prediction(
        image_id=image.id,
        defect_code="PS",
        defect_name="Pitted Surface",
        confidence=95.5
    )

    db.add(prediction)
    db.flush()

    db.refresh(image)
    db.refresh(prediction)

    assert image.id is not None
    assert prediction.id is not None
    assert prediction.image_id == image.id
    assert image.prediction.id == prediction.id
    assert prediction.image.id == image.id


def test_prediction_with_invalid_image_id(db):

    prediction = Prediction(
        image_id=999999999,
        defect_code="PS",
        defect_name="Pitted Surface",
        confidence=95.5
    )

    db.add(prediction)

    with pytest.raises(IntegrityError):
        db.flush()

    db.rollback()


def test_duplicate_prediction_for_same_image(db):

    image = create_test_image(db)

    prediction1 = Prediction(
        image_id=image.id,
        defect_code="PS",
        defect_name="Pitted Surface",
        confidence=95.5
    )

    db.add(prediction1)
    db.flush()

    prediction2 = Prediction(
        image_id=image.id,
        defect_code="In",
        defect_name="Inclusion",
        confidence=85.5
    )

    db.add(prediction2)

    with pytest.raises(IntegrityError):
        db.flush()

    db.rollback()
