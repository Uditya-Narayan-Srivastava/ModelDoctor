import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, percentage, ratio, safe_str


class NearConstantColumnDiagnostic(Diagnostic):
    """
    Feature columns where one value dominates the non-missing rows.

    proportion = dominant_count / non_missing_count. Missing cells are
    not a value (same rule as the constant-column check), so they are
    excluded from the denominator and reported as `missing_count`.
    Decisions use the rounded proportion shown in the evidence.

    Not reported here: columns with a single distinct value (that is
    CONSTANT_COLUMN, M5.2) and columns with no values at all. The
    target is excluded. Small datasets need no special case: with n
    non-missing values a non-constant column has proportion <= (n-1)/n,
    so it can only reach a threshold t once n is large enough.
    Ties for the dominant value resolve to the alphabetically first
    value so results are deterministic.
    """

    name = "near_constant_columns"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0:
            return []

        ladder = context.config.near_constant_ladder
        max_length = context.config.max_string_length
        per_column: dict[str, dict] = {}

        for column in context.feature_columns:
            series = df[column]
            non_null_count = int(series.count())
            if non_null_count == 0:
                continue

            counts = series.value_counts()  # excludes missing, sorted descending
            if len(counts) < 2:
                continue  # genuinely constant: owned by ConstantColumnDiagnostic

            top_count = int(counts.iloc[0])
            proportion = ratio(top_count, non_null_count)
            if not ladder.reached(proportion):
                continue

            tied = counts.index[counts == top_count]
            per_column[column] = {
                "dominant_value": min(safe_str(v, max_length) for v in tied),
                "dominant_count": top_count,
                "proportion": proportion,
                "percentage": percentage(top_count, non_null_count),
                "other_value_count": non_null_count - top_count,
                "unique_count": int(len(counts)),
                "non_null_count": non_null_count,
                "missing_count": row_count - non_null_count,
            }

        if not per_column:
            return []

        max_column = max(per_column, key=lambda c: per_column[c]["proportion"])
        max_proportion = per_column[max_column]["proportion"]

        return [
            DiagnosticFinding(
                issue_code="NEAR_CONSTANT_COLUMN",
                category=Category.COLUMN_STRUCTURE,
                severity=ladder.severity_for(max_proportion),
                title="Near-constant columns detected",
                message=(
                    f"Potential near-constant column(s) detected: "
                    f"{describe_columns(list(per_column))}. One value makes up "
                    f"{per_column[max_column]['percentage']}% of the non-missing values in "
                    f"'{max_column}', leaving little variation for a model to learn from."
                ),
                affected_columns=list(per_column),
                evidence={
                    "row_count": row_count,
                    "threshold_proportion": ladder.floor,
                    "max_proportion": max_proportion,
                    "max_proportion_column": max_column,
                    "per_column": per_column,
                },
            )
        ]