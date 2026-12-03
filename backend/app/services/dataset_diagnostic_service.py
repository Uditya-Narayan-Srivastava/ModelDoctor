import logging
import uuid

from sqlalchemy.orm import Session

from app.core.exceptions import (
    DatasetNotDiagnosableError,
    DatasetNotFoundError,
    TargetColumnNotFoundError,
)
from app.ml.dataset.diagnostics.engine import DatasetDiagnosticEngine
from app.ml.dataset.diagnostics.findings import DiagnosticReport
from app.ml.dataset.exceptions import DatasetLoadError, DiagnosticInputError
from app.ml.dataset.loader import DatasetLoader
from app.repositories.dataset_repository import DatasetRepository

logger = logging.getLogger(__name__)

# Issue code produced by TargetDiagnostic (M5.4) for an unknown target.
TARGET_NOT_FOUND = "TARGET_NOT_FOUND"


class DatasetDiagnosticService:
    """
    Connects the database (where the Dataset record and its file path
    live) to the framework-agnostic ML engine. It loads the stored
    CSV with the M4 loader, runs the engine, and translates failures
    into application errors. It never writes to the dataset file or
    to the database.
    """

    def __init__(self, db: Session, engine: DatasetDiagnosticEngine | None = None) -> None:
        self._repo = DatasetRepository(db)
        self._loader = DatasetLoader()
        self._engine = engine or DatasetDiagnosticEngine()

    def diagnose_dataset(
        self, dataset_id: uuid.UUID, target_column: str | None = None
    ) -> DiagnosticReport:
        dataset = self._repo.get_by_id(dataset_id)
        if dataset is None:
            raise DatasetNotFoundError(dataset_id)

        logger.info("Diagnosis started dataset_id=%s target=%s", dataset_id, target_column)

        try:
            df = self._loader.load(dataset.file_path)
        except DatasetLoadError as exc:
            logger.warning("Diagnosis aborted, load failed dataset_id=%s code=%s", dataset_id, exc.code)
            raise DatasetNotDiagnosableError(
                [{"code": exc.code, "message": exc.message}]
            ) from exc

        try:
            report = self._engine.run(df, target_column=target_column, dataset_id=str(dataset.id))
        except DiagnosticInputError as exc:
            logger.warning("Diagnosis aborted, invalid dataset dataset_id=%s code=%s", dataset_id, exc.code)
            raise DatasetNotDiagnosableError(exc.details.get("errors", [])) from exc

        # A target the caller named but that does not exist is a bad request,
        # not a successful diagnosis: report it as an error with the valid names.
        for finding in report.findings:
            if finding.issue_code == TARGET_NOT_FOUND:
                raise TargetColumnNotFoundError(
                    column=target_column,
                    available_columns=finding.evidence["available_columns"],
                )

        logger.info(
            "Diagnosis completed dataset_id=%s findings=%s highest=%s",
            dataset_id,
            report.total_findings,
            report.highest_severity,
        )
        return report