from dataclasses import dataclass, field


@dataclass
class ValidationIssue:
    code: str
    message: str


@dataclass
class DatasetMetadata:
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


@dataclass
class ValidationResult:
    valid: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    metadata: DatasetMetadata | None = None