import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, safe_str


class ConstantColumnDiagnostic(Diagnostic):
    """
    Feature columns whose non-missing values are all identical.

    Missing-value rule: missing cells are NOT counted as a value, so
    [1, 1, NaN] has one distinct value and is constant (the evidence
    records how many cells were missing). A column with no non-missing
    values has zero distinct values and is NOT reported here; the
    missing-values check reports it at 100%. The target is excluded
    (a constant target is a target problem, M5.4). Empty datasets
    produce no finding. Note that a one-row dataset makes every
    column trivially constant.
    """

    name = "constant_columns"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0:
            return []

        max_length = context.config.max_string_length
        per_column: dict[str, dict] = {}

        for column in context.feature_columns:
            series = df[column]
            if series.nunique(dropna=True) != 1:
                continue

            non_null_count = int(series.count())
            per_column[column] = {
                "unique_count": 1,
                "constant_value": safe_str(series.dropna().iloc[0], max_length),
                "non_null_count": non_null_count,
                "missing_count": row_count - non_null_count,
            }

        if not per_column:
            return []

        return [
            DiagnosticFinding(
                issue_code="CONSTANT_COLUMN",
                category=Category.COLUMN_STRUCTURE,
                severity=context.config.constant_column_severity,
                title="Constant columns detected",
                message=(
                    f"{len(per_column)} column(s) contain a single distinct value and "
                    f"provide no variation: {describe_columns(list(per_column))}."
                ),
                affected_columns=list(per_column),
                evidence={"row_count": row_count, "per_column": per_column},
            )
        ]