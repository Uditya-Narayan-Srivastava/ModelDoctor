import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.target_task import CLASSIFICATION
from app.ml.dataset.diagnostics.utils import class_label, percentage, ratio


class ClassImbalanceDiagnostic(Diagnostic):
    """
    Class distribution of a classification target.

    Runs only when context.target_task is "classification"; regression
    or unknown targets are skipped. Missing target values are not a
    class: proportions are relative to the labelled (non-missing) rows
    and the missing count is reported separately.

        imbalance_ratio = majority_count / minority_count  (2 decimals)

    A target with fewer than two classes produces nothing here (the
    single-class case is TARGET_SINGLE_CLASS). The decision uses the
    rounded ratio shown in the evidence. Imbalance is something to be
    aware of, not automatically harmful, so the wording is "potential".
    Ties are ordered by class label so results are deterministic.
    """

    name = "class_imbalance"
    requires_target = True

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.has_target or context.target_task != CLASSIFICATION:
            return []

        target = context.target_column
        row_count = len(df)
        if target not in df.columns or row_count == 0:
            return []

        counts = df[target].value_counts(dropna=True)
        if len(counts) < 2:
            return []

        max_length = context.config.max_string_length
        classes = sorted(
            ((class_label(label, max_length), int(count)) for label, count in counts.items()),
            key=lambda item: (-item[1], item[0]),
        )
        labelled = sum(count for _, count in classes)
        majority_label, majority_count = classes[0]
        minority_label, minority_count = classes[-1]

        imbalance_ratio = round(majority_count / minority_count, 2)
        ladder = context.config.imbalance_ladder
        if not ladder.reached(imbalance_ratio):
            return []

        def describe(label: str, count: int) -> dict:
            return {
                "class": label,
                "count": count,
                "proportion": ratio(count, labelled),
                "percentage": percentage(count, labelled),
            }

        majority = describe(majority_label, majority_count)
        minority = describe(minority_label, minority_count)

        return [
            DiagnosticFinding(
                issue_code="CLASS_IMBALANCE",
                category=Category.TARGET,
                severity=ladder.severity_for(imbalance_ratio),
                title="Class imbalance detected",
                message=(
                    f"Potential class imbalance detected in '{target}': class "
                    f"'{majority_label}' is {majority['percentage']}% of labelled rows and "
                    f"class '{minority_label}' is {minority['percentage']}% "
                    f"(ratio {imbalance_ratio}:1)."
                ),
                affected_columns=[target],
                evidence={
                    "target_column": target,
                    "target_task": context.target_task,
                    "class_count": len(classes),
                    "non_null_count": labelled,
                    "missing_count": row_count - labelled,
                    "threshold_ratio": ladder.floor,
                    "imbalance_ratio": imbalance_ratio,
                    "majority_class": majority,
                    "minority_class": minority,
                    "class_distribution": [describe(label, count) for label, count in classes],
                },
            )
        ]