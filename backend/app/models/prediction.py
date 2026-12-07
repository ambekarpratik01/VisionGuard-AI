from datetime import datetime

from sqlalchemy import (
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from backend.app.database.connection import Base


class Prediction(Base):

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    image_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("uploaded_images.id"),
        nullable=False,
        unique=True
    )

    defect_code: Mapped[str] = mapped_column(
        String(10),
        nullable=False
    )

    defect_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    image = relationship(
        "UploadedImage",
        back_populates="prediction"
    )