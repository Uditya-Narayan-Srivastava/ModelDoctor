import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, percentage


class MissingValueDiagnostic(Diagnostic):
    """
    Missing cells (NaN/blank) per column.

    Reports only affected columns. The target column is excluded when
    one is set: missing targets are a different, usually more serious
    problem reported by the target diagnostics (M5.4), and reporting
    them in both places would double-count. Severity comes from the
    highest per-column missing percentage, using the rounded value
    that is shown in the evidence. Empty datasets produce no finding.
    """

    name = "missing_values"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        columns = context.feature_columns
        if row_count == 0 or not columns:
            return []

        counts = {column: int(df[column].isna().sum()) for column in columns}
        affected = {column: count for column, count in counts.items() if count > 0}
        if not affected:
            return []

        per_column = {
            column: {
                "missing_count": count,
                "missing_percentage": percentage(count, row_count),
            }
            for column, count in affected.items()
        }
        max_column = max(per_column, key=lambda c: per_column[c]["missing_percentage"])
        max_pct = per_column[max_column]["missing_percentage"]
        rows_with_missing = int(df[list(affected)].isna().any(axis=1).sum())

        return [
            DiagnosticFinding(
                issue_code="MISSING_VALUES",
                category=Category.DATA_QUALITY,
                severity=context.config.missing_value_ladder.severity_for(max_pct),
                title="Missing values detected",
                message=(
                    f"Potential missing-value issue detected in {len(per_column)} column(s): "
                    f"{describe_columns(list(per_column))}. The highest missing rate is "
                    f"{max_pct}% (column '{max_column}')."
                ),
                affected_columns=list(per_column),
                evidence={
                    "row_count": row_count,
                    "columns_checked": len(columns),
                    "total_missing_cells": sum(affected.values()),
                    "rows_with_missing_values": rows_with_missing,
                    "rows_with_missing_percentage": percentage(rows_with_missing, row_count),
                    "max_missing_percentage": max_pct,
                    "max_missing_column": max_column,
                    "per_column": per_column,
                },
            )
        ]