import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.dataset import Dataset


class DatasetRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(self, dataset: Dataset) -> Dataset:
        self._db.add(dataset)
        self._db.commit()
        self._db.refresh(dataset)
        return dataset

    def get_by_id(self, dataset_id: uuid.UUID) -> Dataset | None:
        return self._db.get(Dataset, dataset_id)

    def list_by_project(self, project_id: uuid.UUID) -> list[Dataset]:
        stmt = (
            select(Dataset)
            .where(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
        )
        return list(self._db.scalars(stmt).all())

    def count_by_file_path(self, file_path: str) -> int:
        """How many dataset records still point at this stored file."""
        stmt = select(func.count()).select_from(Dataset).where(Dataset.file_path == file_path)
        return int(self._db.scalar(stmt) or 0)

    def delete(self, dataset: Dataset) -> None:
        self._db.delete(dataset)
        self._db.commit()