import math

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding
from app.ml.dataset.diagnostics.utils import describe_columns, percentage, round4


class OutlierDiagnostic(Diagnostic):
    """
    IQR-method outliers in numeric feature columns.

        IQR   = Q3 - Q1       (pandas quantiles, linear interpolation)
        lower = Q1 - k * IQR  upper = Q3 + k * IQR   (k = outlier_iqr_multiplier)
        outlier: value < lower or value > upper (strict)

    An outlier is an observation worth investigating, NOT automatically
    an error; nothing is removed or changed.

    Valid observations are the non-missing, finite values (inf is
    excluded and counted as `non_finite_count`). A column is skipped,
    with the reason recorded in `skipped_columns`, when it has
      NO_VALID_VALUES     no valid observations
      INSUFFICIENT_VALUES fewer valid observations than
                          outlier_min_unique_values
      CONSTANT_COLUMN     a single distinct value
      FEW_UNIQUE_VALUES   fewer distinct values than
                          outlier_min_unique_values (codes/flags)
      ZERO_IQR            Q1 == Q3, so every deviation would count
      NON_FINITE_STATISTICS  the quartiles or bounds overflow to infinity
                          (values near the float limit), so they cannot
                          be reported as numbers
    Only columns with outliers appear in the finding; if none have
    any, no finding is produced. The target and boolean columns are
    never checked. Severity follows the highest per-column outlier
    percentage (the rounded value shown in the evidence).
    """

    name = "numerical_outliers"

    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        row_count = len(df)
        if row_count == 0:
            return []

        config = context.config
        minimum = config.outlier_min_unique_values
        per_column: dict[str, dict] = {}
        skipped: dict[str, str] = {}
        checked = 0

        for column in context.feature_numeric_columns:
            present = df[column].dropna()
            values = present[np.isfinite(present)]
            valid_count = int(len(values))

            if valid_count == 0:
                skipped[column] = "NO_VALID_VALUES"
                continue
            if valid_count < minimum:
                skipped[column] = "INSUFFICIENT_VALUES"
                continue
            unique_count = int(values.nunique())
            if unique_count == 1:
                skipped[column] = "CONSTANT_COLUMN"
                continue
            if unique_count < minimum:
                skipped[column] = "FEW_UNIQUE_VALUES"
                continue

            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                skipped[column] = "ZERO_IQR"
                continue

            lower = q1 - config.outlier_iqr_multiplier * iqr
            upper = q3 + config.outlier_iqr_multiplier * iqr
            if not all(math.isfinite(v) for v in (q1, q3, iqr, lower, upper)):
                skipped[column] = "NON_FINITE_STATISTICS"
                continue

            checked += 1
            below = int((values < lower).sum())
            above = int((values > upper).sum())
            outlier_count = below + above
            if outlier_count == 0:
                continue

            per_column[column] = {
                "q1": round4(q1),
                "q3": round4(q3),
                "iqr": round4(iqr),
                "lower_bound": round4(lower),
                "upper_bound": round4(upper),
                "outlier_count": outlier_count,
                "outlier_percentage": percentage(outlier_count, valid_count),
                "below_lower_count": below,
                "above_upper_count": above,
                "min_value": round4(values.min()),
                "max_value": round4(values.max()),
                "non_null_count": valid_count,
                "non_finite_count": int(len(present) - valid_count),
                "missing_count": row_count - int(len(present)),
            }

        if not per_column:
            return []

        max_column = max(per_column, key=lambda c: per_column[c]["outlier_percentage"])
        max_pct = per_column[max_column]["outlier_percentage"]

        return [
            DiagnosticFinding(
                issue_code="NUMERICAL_OUTLIERS",
                category=Category.DATA_QUALITY,
                severity=config.outlier_ladder.severity_for(max_pct),
                title="Numerical outliers detected",
                message=(
                    f"Potential outliers detected by the IQR method in {len(per_column)} "
                    f"numeric column(s): {describe_columns(list(per_column))}. The highest "
                    f"outlier rate is {max_pct}% (column '{max_column}'). Outliers warrant "
                    "investigation but are not necessarily errors."
                ),
                affected_columns=list(per_column),
                evidence={
                    "row_count": row_count,
                    "method": "IQR",
                    "iqr_multiplier": config.outlier_iqr_multiplier,
                    "quantile_method": "linear interpolation (pandas default)",
                    "columns_checked": checked,
                    "max_outlier_percentage": max_pct,
                    "max_outlier_column": max_column,
                    "skipped_columns": skipped,
                    "per_column": per_column,
                },
            )
        ]