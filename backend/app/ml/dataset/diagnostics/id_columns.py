import re

import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, ratio

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")

STRONG = "strong"
WEAK = "weak"


def _name_tokens(name: str) -> set[str]:
    """'applicantId' / 'applicant_id' / 'Applicant-ID' -> {'applicant', 'id'}"""
    spaced = _CAMEL_BOUNDARY.sub(" ", str(name))
    return {token.lower() for token in _NON_ALNUM.split(spaced) if token}


def _is_consecutive(series: pd.Series) -> bool:
    """True for integers increasing by exactly 1 each row (1, 2, 3, ...)."""
    if len(series) < 2:
        return False
    return bool((series.diff().dropna() == 1).all())


class IdColumnDiagnostic(Diagnostic):
    """
    Feature columns that may be row identifiers rather than predictors.

    Near-uniqueness is REQUIRED: a column name alone never triggers a
    finding. uniqueness_ratio = unique_count / non_missing_count must
    reach id_uniqueness_threshold, over at least id_min_non_null_rows
    non-missing values (uniqueness means nothing on tiny samples).

    Candidates are categorical (text) columns and integer columns;
    float columns are skipped because continuous measurements are
    legitimately near-unique. Evidence strength:
      strong  near-unique AND (id-like name token OR consecutive integers)
      weak    near-unique text column with neither signal (could equally
              be free text, names or emails)
      none    a near-unique integer with no name/sequence signal (e.g.
              an income) is not reported at all
    Severity is the configured strong severity if any column is
    strong, otherwise the weak severity. Columns are never modified.
    """

    name = "potential_id_columns"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0:
            return []

        config = context.config
        text_columns = set(context.feature_categorical_columns)
        integer_columns = {
            c for c in context.feature_numeric_columns if pd.api.types.is_integer_dtype(df[c])
        }
        per_column: dict[str, dict] = {}

        for column in context.feature_columns:
            if column not in text_columns and column not in integer_columns:
                continue

            series = df[column]
            non_null_count = int(series.count())
            if non_null_count < config.id_min_non_null_rows:
                continue

            unique_count = int(series.nunique(dropna=True))
            uniqueness_ratio = ratio(unique_count, non_null_count)
            if uniqueness_ratio < config.id_uniqueness_threshold:
                continue

            is_text = column in text_columns
            matched_tokens = sorted(_name_tokens(column) & config.id_name_tokens)
            consecutive = (not is_text) and _is_consecutive(series)

            reasons = [
                f"{unique_count} of {non_null_count} non-missing values are unique "
                f"(ratio {uniqueness_ratio})."
            ]
            if matched_tokens:
                reasons.append(
                    f"Column name contains identifier token(s): {', '.join(matched_tokens)}."
                )
            if consecutive:
                reasons.append("Integer values increase by exactly 1 on every row.")

            if matched_tokens or consecutive:
                strength = STRONG
            elif is_text:
                strength = WEAK
                reasons.append(
                    "No identifier-style name or sequence was found; this may instead be "
                    "free text, names or similar."
                )
            else:
                continue  # near-unique integer with no identifier evidence

            per_column[column] = {
                "evidence_strength": strength,
                "unique_count": unique_count,
                "non_null_count": non_null_count,
                "missing_count": row_count - non_null_count,
                "uniqueness_ratio": uniqueness_ratio,
                "dtype": str(series.dtype),
                "name_matches_id_pattern": bool(matched_tokens),
                "is_consecutive_integer": consecutive,
                "reasons": reasons,
            }

        if not per_column:
            return []

        strong_columns = [c for c, info in per_column.items() if info["evidence_strength"] == STRONG]
        weak_columns = [c for c, info in per_column.items() if info["evidence_strength"] == WEAK]
        severity = (
            config.potential_id_strong_severity if strong_columns else config.potential_id_weak_severity
        )

        return [
            DiagnosticFinding(
                issue_code="POTENTIAL_ID_COLUMN",
                category=Category.COLUMN_STRUCTURE,
                severity=severity,
                title="Potential identifier columns detected",
                message=(
                    f"Potential identifier column(s) detected: "
                    f"{describe_columns(list(per_column))}. Nearly every value is unique, "
                    "which can let a model memorise rows instead of learning patterns. "
                    "Review before using as features."
                ),
                affected_columns=list(per_column),
                evidence={
                    "row_count": row_count,
                    "threshold_uniqueness_ratio": config.id_uniqueness_threshold,
                    "min_non_null_rows": config.id_min_non_null_rows,
                    "columns_by_strength": {STRONG: strong_columns, WEAK: weak_columns},
                    "per_column": per_column,
                },
            )
        ]