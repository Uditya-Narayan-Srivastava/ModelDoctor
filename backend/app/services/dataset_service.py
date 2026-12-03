import logging
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import (
    DatasetNotFoundError,
    FileTooLargeError,
    InvalidDatasetError,
    UnsupportedFileTypeError,
)
from app.models.dataset import Dataset
from app.repositories.dataset_repository import DatasetRepository
from app.services.project_service import ProjectService
from app.services.storage_service import LocalDatasetStorage

logger = logging.getLogger(__name__)

ALLOWED_EXTENSION = ".csv"


class DatasetService:
    def __init__(self, db: Session) -> None:
        self._repo = DatasetRepository(db)
        self._project_service = ProjectService(db)
        self._storage = LocalDatasetStorage()
        self._settings = get_settings()

    def upload_dataset(
        self,
        project_id: uuid.UUID,
        original_filename: str | None,
        file_bytes: bytes,
    ) -> Dataset:
        # Confirms the project exists; raises ProjectNotFoundError otherwise.
        self._project_service.get_project(project_id)

        if not original_filename:
            raise InvalidDatasetError("Uploaded file has no filename.")

        extension = Path(original_filename).suffix.lower()
        if extension != ALLOWED_EXTENSION:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{extension}'. Only .csv is supported."
            )

        if len(file_bytes) == 0:
            raise InvalidDatasetError("Uploaded file is empty.")

        if len(file_bytes) > self._settings.max_upload_size:
            raise FileTooLargeError(
                f"File exceeds the maximum allowed size of "
                f"{self._settings.max_upload_size} bytes."
            )

        # Structural validation — we don't trust the extension alone.
        # Only UTF-8 is accepted: pandas decodes strictly, and we never
        # guess another encoding, because a wrong guess (e.g. latin-1 for
        # UTF-16 or cp1252 text) would silently turn the data into garbage.
        try:
            df = pd.read_csv(BytesIO(file_bytes))
        except UnicodeDecodeError as exc:
            logger.warning("Upload rejected, not valid UTF-8 project_id=%s", project_id)
            raise InvalidDatasetError(
                "The file is not valid UTF-8 text. Save the CSV with UTF-8 "
                "encoding and upload it again."
            ) from exc
        except pd.errors.EmptyDataError as exc:
            raise InvalidDatasetError("CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise InvalidDatasetError(f"Malformed CSV file: {exc}") from exc

        row_count, column_count = df.shape

        safe_original_name = Path(original_filename).name  # strips any path components
        stored_filename, file_path = self._storage.save(file_bytes, ALLOWED_EXTENSION)

        dataset = Dataset(
            project_id=project_id,
            original_filename=safe_original_name,
            stored_filename=stored_filename,
            file_path=file_path,
            file_size=len(file_bytes),
            file_type="csv",
            row_count=row_count,
            column_count=column_count,
            status="UPLOADED",
        )

        try:
            created = self._repo.create(dataset)
        except Exception:
            # Don't leave an orphaned file behind if the DB write fails.
            self._storage.delete(file_path)
            raise

        logger.info(
            "Dataset uploaded project_id=%s dataset_id=%s rows=%s columns=%s",
            project_id, created.id, row_count, column_count,
        )
        return created

    def get_dataset(self, dataset_id: uuid.UUID) -> Dataset:
        dataset = self._repo.get_by_id(dataset_id)
        if dataset is None:
            raise DatasetNotFoundError(dataset_id)
        return dataset

    def list_datasets_for_project(self, project_id: uuid.UUID) -> list[Dataset]:
        self._project_service.get_project(project_id)  # 404 if project missing
        return self._repo.list_by_project(project_id)

    def delete_dataset(self, dataset_id: uuid.UUID) -> None:
        dataset = self.get_dataset(dataset_id)
        self._storage.delete(dataset.file_path)
        self._repo.delete(dataset)