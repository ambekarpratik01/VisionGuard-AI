from backend.app.database.connection import engine, Base
from backend.app.models import UploadedImage, Prediction


def create_tables():
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")


if __name__ == "__main__":
    create_tables()