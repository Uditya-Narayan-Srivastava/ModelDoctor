from typing import Any


class DatasetLoadError(Exception):
    """
    Raised by DatasetLoader when a file cannot be turned into a usable
    DataFrame (missing, empty, corrupted, undecodable, malformed).

    `code` is a stable, machine-readable identifier — the same codes
    used in ValidationResult.errors — so the service layer can fold a
    loader failure into a structured validation response instead of
    treating it as an unhandled exception.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class DiagnosticInputError(Exception):
    """
    Raised by the diagnostic engine when the dataset it was handed is
    structurally invalid (empty, blank column names, ...) and therefore
    cannot be diagnosed.

    Like DatasetLoadError it carries a stable `code` and structured
    `details`, and knows nothing about HTTP; the service layer decides
    how to translate it into an API error.
    """

    def __init__(
        self, code: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)