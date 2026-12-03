import pandas as pd
import pytest

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.target_task import infer_target_task


@pytest.fixture
def make_context():
    """
    Factory that builds a DiagnosticContext straight from a DataFrame,
    so diagnostics can be unit-tested without the loader/validator.
    Works for empty DataFrames too (the validator rejects those).
    When the target exists in the DataFrame, target_task is inferred.
    """

    def _make(
        df: pd.DataFrame,
        target_column: str | None = None,
        config: DiagnosticConfig | None = None,
    ) -> DiagnosticContext:
        resolved = config or DiagnosticConfig()
        boolean = tuple(c for c in df.columns if pd.api.types.is_bool_dtype(df[c]))
        numeric = tuple(
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and c not in boolean
        )
        categorical = tuple(c for c in df.columns if c not in boolean and c not in numeric)

        target_task = None
        if target_column is not None and target_column in df.columns:
            target_task = infer_target_task(df[target_column], resolved)

        return DiagnosticContext(
            config=resolved,
            row_count=len(df),
            column_names=tuple(df.columns),
            numeric_columns=numeric,
            categorical_columns=categorical,
            boolean_columns=boolean,
            target_column=target_column,
            target_task=target_task,
        )

    return _make