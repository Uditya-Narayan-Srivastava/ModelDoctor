import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, ratio


class CardinalityDiagnostic(Diagnostic):
    """
    Categorical feature columns with many distinct values.

    A column is reported when
        unique_count >= high_cardinality_ladder.floor      (absolute size)
        and cardinality_ratio < id_uniqueness_threshold    (not ID-like)
    where cardinality_ratio = unique_count / non_missing_count.
    Columns at or above the ID threshold belong to the potential-ID
    check, so one column is never reported by both (the two checks use
    the same rounded ratio, leaving no gap or overlap).

    High cardinality is a modelling concern (e.g. one-hot encoding
    explodes, categories become rare), not an error, so the finding
    says "potential" and the evidence includes rows_per_category to
    help a human judge. Missing cells are not a category. Only
    categorical columns are considered, never the target.
    """

    name = "high_cardinality"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0:
            return []

        config = context.config
        ladder = config.high_cardinality_ladder
        per_column: dict[str, dict] = {}

        for column in context.feature_categorical_columns:
            series = df[column]
            unique_count = int(series.nunique(dropna=True))
            if not ladder.reached(unique_count):
                continue

            non_null_count = int(series.count())
            cardinality_ratio = ratio(unique_count, non_null_count)
            if cardinality_ratio >= config.id_uniqueness_threshold:
                continue  # ID-like: reported by IdColumnDiagnostic

            per_column[column] = {
                "unique_count": unique_count,
                "non_null_count": non_null_count,
                "missing_count": row_count - non_null_count,
                "cardinality_ratio": cardinality_ratio,
                "rows_per_category": round(non_null_count / unique_count, 2),
            }

        if not per_column:
            return []

        max_column = max(per_column, key=lambda c: per_column[c]["unique_count"])
        max_unique = per_column[max_column]["unique_count"]

        return [
            DiagnosticFinding(
                issue_code="HIGH_CARDINALITY",
                category=Category.COLUMN_STRUCTURE,
                severity=ladder.severity_for(max_unique),
                title="High-cardinality categorical columns detected",
                message=(
                    f"Potential high-cardinality issue in {len(per_column)} categorical "
                    f"column(s): {describe_columns(list(per_column))}. The largest, "
                    f"'{max_column}', has {max_unique} distinct values. Review whether "
                    "these need grouping or special encoding."
                ),
                affected_columns=list(per_column),
                evidence={
                    "row_count": row_count,
                    "threshold_unique_count": ladder.floor,
                    "max_unique_count": max_unique,
                    "max_unique_column": max_column,
                    "per_column": per_column,
                },
            )
        ]