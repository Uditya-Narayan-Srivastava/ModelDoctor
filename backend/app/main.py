import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import (
    DatasetNotDiagnosableError,
    DatasetNotFoundError,
    DatasetStorageError,
    FileTooLargeError,
    InvalidDatasetError,
    ProjectNotFoundError,
    TargetColumnNotFoundError,
    UnsupportedFileTypeError,
)
from app.core.logging import setup_logging

settings = get_settings()
setup_logging(debug=settings.debug)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="ModelDoctor",
    description="ML model diagnosis and remediation platform.",
    version="0.1.0",
)

app.include_router(api_router, prefix="/api")


def _error_response(status_code: int, detail: str, **extra: object) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail, **extra})


@app.exception_handler(ProjectNotFoundError)
def project_not_found_handler(request: Request, exc: ProjectNotFoundError) -> JSONResponse:
    return _error_response(status.HTTP_404_NOT_FOUND, str(exc))


@app.exception_handler(DatasetNotFoundError)
def dataset_not_found_handler(request: Request, exc: DatasetNotFoundError) -> JSONResponse:
    return _error_response(status.HTTP_404_NOT_FOUND, str(exc))


@app.exception_handler(UnsupportedFileTypeError)
def unsupported_file_type_handler(
    request: Request, exc: UnsupportedFileTypeError
) -> JSONResponse:
    return _error_response(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc))


@app.exception_handler(InvalidDatasetError)
def invalid_dataset_handler(request: Request, exc: InvalidDatasetError) -> JSONResponse:
    return _error_response(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))


@app.exception_handler(FileTooLargeError)
def file_too_large_handler(request: Request, exc: FileTooLargeError) -> JSONResponse:
    return _error_response(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, str(exc))


@app.exception_handler(DatasetStorageError)
def dataset_storage_error_handler(request: Request, exc: DatasetStorageError) -> JSONResponse:
    logger.error("Dataset storage error: %s", exc)
    return _error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal storage error."
    )


@app.exception_handler(TargetColumnNotFoundError)
def target_column_not_found_handler(
    request: Request, exc: TargetColumnNotFoundError
) -> JSONResponse:
    return _error_response(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        str(exc),
        available_columns=exc.available_columns,
    )


@app.exception_handler(DatasetNotDiagnosableError)
def dataset_not_diagnosable_handler(
    request: Request, exc: DatasetNotDiagnosableError
) -> JSONResponse:
    return _error_response(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc), errors=exc.errors)


@app.on_event("startup")
def on_startup() -> None:
    logger.info("ModelDoctor starting up (env=%s)", settings.app_env)