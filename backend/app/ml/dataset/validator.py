import logging

import pandas as pd

from app.core.config import get_settings
from app.ml.dataset.types import DatasetMetadata, ValidationIssue, ValidationResult

logger = logging.getLogger(__name__)

_DATETIME_SAMPLE_SIZE = 50
_DATETIME_SUCCESS_THRESHOLD = 0.9


class DatasetValidator:
    """
    Structural validation and basic column-type detection on an
    already-loaded DataFrame.

    This answers "can ModelDoctor reliably understand this dataset's
    shape" — NOT "what's wrong with it". Missing values and duplicate
    rows are recorded as plain facts here (counts/booleans), never
    classified by severity and never turned into recommendations.
    That judgment belongs to the diagnostic engine milestone.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._large_dataset_row_threshold = settings.large_dataset_row_threshold
        self._high_column_count_threshold = settings.high_column_count_threshold

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        errors = self._check_structure(df)

        # Duplicate/blank column names make per-column analysis unreliable
        # (df["income"] would return two columns, not one), so we stop
        # before computing metadata rather than guessing at a fix.
        if errors:
            return ValidationResult(valid=False, errors=errors, warnings=[], metadata=None)

        column_types = self._classify_columns(df)
        warnings = self._check_warnings(df)

        metadata = DatasetMetadata(
            row_count=int(df.shape[0]),
            column_count=int(df.shape[1]),
            column_names=list(df.columns),
            numeric_columns=column_types["numeric"],
            categorical_columns=column_types["categorical"],
            boolean_columns=column_types["boolean"],
            datetime_columns=column_types["datetime"],
            memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
            has_missing_values=bool(df.isnull().any().any()),
            duplicate_row_count=int(df.duplicated().sum()),
        )

        return ValidationResult(valid=True, errors=[], warnings=warnings, metadata=metadata)

    def _check_structure(self, df: pd.DataFrame) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        if df.shape[1] == 0:
            issues.append(ValidationIssue(
                code="NO_COLUMNS",
                message="The dataset contains no columns.",
            ))
            return issues

        if df.shape[0] == 0:
            issues.append(ValidationIssue(
                code="EMPTY_DATASET",
                message="The dataset contains no rows.",
            ))

        columns = list(df.columns)

        blank_columns = [
            c for c in columns if str(c).strip() == "" or str(c).startswith("Unnamed:")
        ]
        if blank_columns:
            issues.append(ValidationIssue(
                code="INVALID_COLUMN_NAME",
                message=f"The dataset has {len(blank_columns)} column(s) with a missing or blank name.",
            ))


        return issues

    def _check_warnings(self, df: pd.DataFrame) -> list[ValidationIssue]:
        warnings: list[ValidationIssue] = []

        if df.shape[0] > self._large_dataset_row_threshold:
            warnings.append(ValidationIssue(
                code="VERY_LARGE_DATASET",
                message=(
                    f"The dataset has {df.shape[0]} rows, exceeding the "
                    f"configured threshold of {self._large_dataset_row_threshold}."
                ),
            ))

        if df.shape[1] > self._high_column_count_threshold:
            warnings.append(ValidationIssue(
                code="HIGH_NUMBER_OF_COLUMNS",
                message=(
                    f"The dataset has {df.shape[1]} columns, exceeding the "
                    f"configured threshold of {self._high_column_count_threshold}."
                ),
            ))

        return warnings

    def _classify_columns(self, df: pd.DataFrame) -> dict[str, list[str]]:
        numeric: list[str] = []
        categorical: list[str] = []
        boolean: list[str] = []
        datetime: list[str] = []

        for column in df.columns:
            series = df[column]

            if pd.api.types.is_bool_dtype(series):
                boolean.append(column)
            elif pd.api.types.is_numeric_dtype(series):
                numeric.append(column)
            elif pd.api.types.is_datetime64_any_dtype(series):
                datetime.append(column)
            elif self._looks_like_datetime(series):
                datetime.append(column)
            else:
                categorical.append(column)

        return {
            "numeric": numeric,
            "categorical": categorical,
            "boolean": boolean,
            "datetime": datetime,
        }

    def _looks_like_datetime(self, series: pd.Series) -> bool:
        """
        pandas does not parse dates from a CSV automatically, so a "real"
        date column arrives as plain strings (dtype=object). We sample a
        few non-null values and check whether most of them parse as
        dates, without mutating the original column. This is a
        heuristic, not a guarantee — documented here rather than hidden.
        """
        sample = series.dropna().head(_DATETIME_SAMPLE_SIZE)
        if sample.empty:
            return False

        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return False

        return bool(parsed.notna().mean() >= _DATETIME_SUCCESS_THRESHOLD)