import uuid

from pydantic import BaseModel


class ValidationIssueResponse(BaseModel):
    code: str
    message: str


class DatasetMetadataResponse(BaseModel):
    row_count: int
    column_count: int
    column_names: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    boolean_columns: list[str]
    datetime_columns: list[str]
    memory_usage_bytes: int
    has_missing_values: bool
    duplicate_row_count: int


class DatasetValidationResponse(BaseModel):
    dataset_id: uuid.UUID
    valid: bool
    errors: list[ValidationIssueResponse]
    warnings: list[ValidationIssueResponse]
    metadata: DatasetMetadataResponse | None