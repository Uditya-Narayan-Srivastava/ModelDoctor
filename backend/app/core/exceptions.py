class ModelDoctorError(Exception):
    """Base class for all application-level (non-HTTP) exceptions."""


class ProjectNotFoundError(ModelDoctorError):
    def __init__(self, project_id: object) -> None:
        self.project_id = project_id
        super().__init__(f"Project '{project_id}' was not found.")


class DatasetNotFoundError(ModelDoctorError):
    def __init__(self, dataset_id: object) -> None:
        self.dataset_id = dataset_id
        super().__init__(f"Dataset '{dataset_id}' was not found.")


class InvalidDatasetError(ModelDoctorError):
    """Raised when a file claims to be a dataset but isn't a usable one
    (empty, malformed CSV, missing filename, etc.)."""


class UnsupportedFileTypeError(ModelDoctorError):
    """Raised when the uploaded file's extension isn't supported."""


class FileTooLargeError(ModelDoctorError):
    """Raised when an uploaded file exceeds the configured size limit."""


class DatasetStorageError(ModelDoctorError):
    """Raised when writing/deleting a dataset file on disk fails."""


class TargetColumnNotFoundError(ModelDoctorError):
    """Raised when a requested target column is not in the dataset."""

    def __init__(self, column: str, available_columns: list[str]) -> None:
        self.column = column
        self.available_columns = available_columns
        super().__init__(f"Target column '{column}' was not found in the dataset.")


class DatasetNotDiagnosableError(ModelDoctorError):
    """
    Raised when a dataset exists but cannot be diagnosed: its stored
    file is missing/unreadable/malformed, or it fails structural
    validation. `errors` holds the stable machine-readable codes.
    """

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        codes = ", ".join(error["code"] for error in errors)
        super().__init__(f"The dataset cannot be diagnosed ({codes}).")