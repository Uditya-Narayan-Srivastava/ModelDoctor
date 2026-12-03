import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import percentage

COUNTING_CONVENTION = (
    "duplicate_count counts every occurrence after the first copy of a row "
    "(a row appearing 3 times contributes 2); percentages are relative to row_count."
)


class DuplicateDiagnostic(Diagnostic):
    """
    Fully duplicated rows (all columns, including the target).

    Counting convention (pandas duplicated(keep="first")):
      duplicate_count             redundant occurrences, i.e. rows that
                                  repeat an earlier row
      unique_row_count            row_count - duplicate_count
      rows_involved_in_duplicates every copy including the first, i.e.
                                  all rows belonging to a repeated record
      duplicate_group_count       distinct records that appear 2+ times
    Missing values compare as equal, so two rows with identical NaNs
    are duplicates. The DataFrame is never modified.
    """

    name = "duplicate_rows"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0 or df.shape[1] == 0:
            return []

        duplicate_count = int(df.duplicated(keep="first").sum())
        if duplicate_count == 0:
            return []

        rows_involved = int(df.duplicated(keep=False).sum())
        duplicate_pct = percentage(duplicate_count, row_count)

        return [
            DiagnosticFinding(
                issue_code="DUPLICATE_ROWS",
                category=Category.DATA_QUALITY,
                severity=context.config.duplicate_ladder.severity_for(duplicate_pct),
                title="Duplicate rows detected",
                message=(
                    f"Potential duplicate-row issue detected: {duplicate_count} redundant "
                    f"row(s) ({duplicate_pct}% of {row_count} rows)."
                ),
                affected_columns=[],
                evidence={
                    "row_count": row_count,
                    "duplicate_count": duplicate_count,
                    "duplicate_percentage": duplicate_pct,
                    "unique_row_count": row_count - duplicate_count,
                    "rows_involved_in_duplicates": rows_involved,
                    "duplicate_group_count": rows_involved - duplicate_count,
                    "counting_convention": COUNTING_CONVENTION,
                },
            )
        ]