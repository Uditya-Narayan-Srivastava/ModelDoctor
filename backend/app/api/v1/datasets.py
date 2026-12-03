import uuid

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.dataset import DatasetResponse
from app.schemas.validation import (
    DatasetMetadataResponse,
    DatasetValidationResponse,
    ValidationIssueResponse,
)
from app.services.dataset_service import DatasetService
from app.services.dataset_validation_service import DatasetValidationService

router = APIRouter(tags=["datasets"])


def get_dataset_service(db: Session = Depends(get_db)) -> DatasetService:
    return DatasetService(db)


def get_dataset_validation_service(db: Session = Depends(get_db)) -> DatasetValidationService:
    return DatasetValidationService(db)


@router.post(
    "/projects/{project_id}/datasets",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a CSV dataset to a project",
)
async def upload_dataset(
    project_id: uuid.UUID,
    file: UploadFile = File(...),
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetResponse:
    file_bytes = await file.read()
    dataset = service.upload_dataset(
        project_id=project_id,
        original_filename=file.filename,
        file_bytes=file_bytes,
    )
    return DatasetResponse.model_validate(dataset)


@router.get(
    "/projects/{project_id}/datasets",
    response_model=list[DatasetResponse],
    summary="List datasets for a project",
)
def list_project_datasets(
    project_id: uuid.UUID,
    service: DatasetService = Depends(get_dataset_service),
) -> list[DatasetResponse]:
    datasets = service.list_datasets_for_project(project_id)
    return [DatasetResponse.model_validate(d) for d in datasets]


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetResponse,
    summary="Get dataset metadata",
)
def get_dataset(
    dataset_id: uuid.UUID,
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetResponse:
    dataset = service.get_dataset(dataset_id)
    return DatasetResponse.model_validate(dataset)


@router.get(
    "/datasets/{dataset_id}/validate",
    response_model=DatasetValidationResponse,
    summary="Load and structurally validate a dataset",
    description=(
        "Loads the dataset's stored CSV and checks whether it can be "
        "reliably understood (readable, non-empty, well-formed column "
        "names). Returns structural metadata and basic column-type "
        "detection. This does NOT assess data quality (missing values, "
        "duplicates, imbalance, etc.) — see the Analysis endpoints for that."
    ),
)
def validate_dataset(
    dataset_id: uuid.UUID,
    service: DatasetValidationService = Depends(get_dataset_validation_service),
) -> DatasetValidationResponse:
    result = service.validate_dataset(dataset_id)
    return DatasetValidationResponse(
        dataset_id=dataset_id,
        valid=result.valid,
        errors=[ValidationIssueResponse(code=e.code, message=e.message) for e in result.errors],
        warnings=[ValidationIssueResponse(code=w.code, message=w.message) for w in result.warnings],
        metadata=(
            DatasetMetadataResponse(**result.metadata.__dict__)
            if result.metadata is not None
            else None
        ),
    )


@router.delete(
    "/datasets/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a dataset",
)
def delete_dataset(
    dataset_id: uuid.UUID,
    service: DatasetService = Depends(get_dataset_service),
) -> None:
    service.delete_dataset(dataset_id)