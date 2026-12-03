import logging
import uuid

from sqlalchemy.orm import Session

from app.core.exceptions import DatasetNotFoundError
from app.ml.dataset.exceptions import DatasetLoadError
from app.ml.dataset.loader import DatasetLoader
from app.ml.dataset.types import ValidationIssue, ValidationResult
from app.ml.dataset.validator import DatasetValidator
from app.repositories.dataset_repository import DatasetRepository

logger = logging.getLogger(__name__)


class DatasetValidationService:
    """
    Bridges the database (where the Dataset record and its file_path
    live) and the framework-agnostic ML loader/validator (which only
    ever sees a file path and a DataFrame).
    """

    def __init__(self, db: Session) -> None:
        self._repo = DatasetRepository(db)
        self._loader = DatasetLoader()
        self._validator = DatasetValidator()

    def validate_dataset(self, dataset_id: uuid.UUID) -> ValidationResult:
        dataset = self._repo.get_by_id(dataset_id)
        if dataset is None:
            raise DatasetNotFoundError(dataset_id)

        try:
            df = self._loader.load(dataset.file_path)
        except DatasetLoadError as exc:
            logger.warning(
                "Dataset load failed dataset_id=%s code=%s", dataset_id, exc.code
            )
            return ValidationResult(
                valid=False,
                errors=[ValidationIssue(code=exc.code, message=exc.message)],
                warnings=[],
                metadata=None,
            )

        result = self._validator.validate(df)
        logger.info(
            "Dataset validated dataset_id=%s valid=%s errors=%s warnings=%s",
            dataset_id, result.valid, len(result.errors), len(result.warnings),
        )
        return result