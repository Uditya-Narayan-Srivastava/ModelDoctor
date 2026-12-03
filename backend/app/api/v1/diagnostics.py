import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.diagnostics import DiagnosticReportResponse, DiagnosticRequest
from app.services.dataset_diagnostic_service import DatasetDiagnosticService

router = APIRouter(tags=["diagnostics"])


def get_dataset_diagnostic_service(db: Session = Depends(get_db)) -> DatasetDiagnosticService:
    return DatasetDiagnosticService(db)


@router.post(
    "/datasets/{dataset_id}/diagnose",
    response_model=DiagnosticReportResponse,
    summary="Diagnose a dataset",
    description=(
        "Runs every deterministic dataset check (missing values, duplicate rows, "
        "constant / near-constant columns, high-cardinality and potential ID columns, "
        "numerical outliers) and, when `target_column` is given, the target checks "
        "(target validity and class imbalance). Returns evidence-backed findings, "
        "severity counts, and which checks ran or were skipped. The dataset is never "
        "modified. The request body is optional."
    ),
    responses={
        404: {"description": "Dataset not found."},
        422: {
            "description": (
                "Unknown target column (response lists `available_columns`), or the "
                "dataset cannot be diagnosed (response lists `errors` with codes such "
                "as FILE_NOT_FOUND, INVALID_CSV, DUPLICATE_COLUMN_NAMES, EMPTY_DATASET)."
            )
        },
    },
)
def diagnose_dataset(
    dataset_id: uuid.UUID,
    payload: DiagnosticRequest | None = None,
    service: DatasetDiagnosticService = Depends(get_dataset_diagnostic_service),
) -> DiagnosticReportResponse:
    target_column = payload.target_column if payload is not None else None
    report = service.diagnose_dataset(dataset_id, target_column)
    return DiagnosticReportResponse.from_report(report)