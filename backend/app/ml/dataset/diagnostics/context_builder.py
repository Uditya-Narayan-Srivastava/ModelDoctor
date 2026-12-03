import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.target_task import infer_target_task
from app.ml.dataset.exceptions import DiagnosticInputError
from app.ml.dataset.validator import DatasetValidator


def build_context(
    df: pd.DataFrame,
    target_column: str | None = None,
    config: DiagnosticConfig | None = None,
) -> DiagnosticContext:
    """
    Builds the DiagnosticContext for a loaded DataFrame.

    The column-type classification comes from the existing M4
    DatasetValidator (consumed, not recomputed). If the dataset fails
    structural validation it cannot be diagnosed reliably, so
    DiagnosticInputError("DATASET_NOT_VALID") is raised with the
    validator's error codes in `details["errors"]`.

    A target column that is not in the DataFrame is NOT an error here:
    the context simply has no target_task, and TargetDiagnostic reports
    it as a TARGET_NOT_FOUND finding. What to do about that is a policy
    decision for the caller (the API turns it into a 422).
    """
    config = config or DiagnosticConfig()

    result = DatasetValidator().validate(df)
    if not result.valid or result.metadata is None:
        raise DiagnosticInputError(
            code="DATASET_NOT_VALID",
            message="The dataset failed structural validation and cannot be diagnosed.",
            details={"errors": [{"code": e.code, "message": e.message} for e in result.errors]},
        )
    metadata = result.metadata

    target_task = None
    if target_column is not None and target_column in df.columns:
        target_task = infer_target_task(df[target_column], config)

    return DiagnosticContext(
        config=config,
        row_count=metadata.row_count,
        column_names=tuple(metadata.column_names),
        numeric_columns=tuple(metadata.numeric_columns),
        categorical_columns=tuple(metadata.categorical_columns),
        boolean_columns=tuple(metadata.boolean_columns),
        datetime_columns=tuple(metadata.datetime_columns),
        target_column=target_column,
        target_task=target_task,
    )