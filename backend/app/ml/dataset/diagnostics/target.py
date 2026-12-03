import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.utils import percentage, ratio, safe_str


class TargetDiagnostic(Diagnostic):
    """
    Validity of the selected target column. Runs only when a target
    was supplied. Findings (all category TARGET):

      TARGET_NOT_FOUND         CRITICAL  the column is not in the dataset
      TARGET_MISSING           ladder    some or all values are missing
      TARGET_SINGLE_CLASS      CRITICAL  one distinct non-missing value
                                         (a class for classification, a
                                         constant for regression)
      TARGET_HIGH_CARDINALITY  config    a text target with more distinct
                                         values than a classification
                                         target should have

    Missing values are never counted as a class/value, so an entirely
    missing target yields TARGET_MISSING (100%, CRITICAL) only. A
    missing target is reported as a finding rather than an exception;
    how the API surfaces it is decided in M5.5. Zero-row datasets give
    no value findings. The DataFrame is never modified.
    """

    name = "target_validity"
    requires_target = True

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.has_target:
            return []

        target = context.target_column
        if target not in df.columns:
            return [self._not_found(df, target)]

        row_count = len(df)
        if row_count == 0:
            return []

        config = context.config
        series = df[target]
        findings: list[DiagnosticFinding] = []

        non_null_count = int(series.count())
        missing_count = row_count - non_null_count
        unique_count = int(series.nunique(dropna=True))

        if missing_count > 0:
            missing_pct = percentage(missing_count, row_count)
            findings.append(
                DiagnosticFinding(
                    issue_code="TARGET_MISSING",
                    category=Category.TARGET,
                    severity=config.target_missing_ladder.severity_for(missing_pct),
                    title="Target column has missing values",
                    message=(
                        f"Target column '{target}' has {missing_count} missing value(s) "
                        f"({missing_pct}% of {row_count} rows). Rows without a target "
                        "cannot be used for supervised training or evaluation."
                    ),
                    affected_columns=[target],
                    evidence={
                        "target_column": target,
                        "row_count": row_count,
                        "missing_count": missing_count,
                        "missing_percentage": missing_pct,
                        "non_null_count": non_null_count,
                    },
                )
            )

        if unique_count == 1:
            findings.append(
                DiagnosticFinding(
                    issue_code="TARGET_SINGLE_CLASS",
                    category=Category.TARGET,
                    severity=Severity.CRITICAL,
                    title="Target column has a single value",
                    message=(
                        f"Target column '{target}' contains only one distinct value, so a "
                        "supervised model has nothing to discriminate between."
                    ),
                    affected_columns=[target],
                    evidence={
                        "target_column": target,
                        "target_task": context.target_task,
                        "unique_count": 1,
                        "only_value": safe_str(
                            series.dropna().iloc[0], config.max_string_length
                        ),
                        "non_null_count": non_null_count,
                        "missing_count": missing_count,
                    },
                )
            )

        is_text = not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if is_text and unique_count > config.classification_max_unique_values:
            findings.append(
                DiagnosticFinding(
                    issue_code="TARGET_HIGH_CARDINALITY",
                    category=Category.TARGET,
                    severity=config.target_high_cardinality_severity,
                    title="Target column has too many distinct values",
                    message=(
                        f"Target column '{target}' is non-numeric with {unique_count} distinct "
                        f"values (more than {config.classification_max_unique_values}); it does "
                        "not look like a usable classification target."
                    ),
                    affected_columns=[target],
                    evidence={
                        "target_column": target,
                        "unique_count": unique_count,
                        "non_null_count": non_null_count,
                        "cardinality_ratio": ratio(unique_count, non_null_count),
                        "classification_max_unique_values": config.classification_max_unique_values,
                    },
                )
            )

        return findings

    @staticmethod
    def _not_found(df: pd.DataFrame, target: str) -> DiagnosticFinding:
        return DiagnosticFinding(
            issue_code="TARGET_NOT_FOUND",
            category=Category.TARGET,
            severity=Severity.CRITICAL,
            title="Target column not found",
            message=f"Target column '{target}' was not found in the dataset.",
            affected_columns=[],
            evidence={
                "target_column": target,
                "column_count": int(df.shape[1]),
                "available_columns": [str(c) for c in df.columns],
            },
        )