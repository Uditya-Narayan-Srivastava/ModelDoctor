import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.outliers import OutlierDiagnostic


def run(df, context):
    return OutlierDiagnostic().diagnose(df, context)


def with_outlier(extra: float) -> pd.DataFrame:
    # 1..20 plus one extra value: n=21, Q1=6, Q3=16, IQR=10, bounds -9 / 31.
    return pd.DataFrame({"x": [float(v) for v in range(1, 21)] + [extra]})


# --- statistics and counts ---------------------------------------------

def test_known_outlier_with_exact_iqr_statistics(make_context):
    df = with_outlier(100.0)

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "NUMERICAL_OUTLIERS"
    assert finding.affected_columns == ["x"]
    info = finding.evidence["per_column"]["x"]
    assert info["q1"] == 6.0
    assert info["q3"] == 16.0
    assert info["iqr"] == 10.0
    assert info["lower_bound"] == -9.0
    assert info["upper_bound"] == 31.0
    assert info["outlier_count"] == 1
    assert info["outlier_percentage"] == 4.76  # 1 / 21
    assert info["above_upper_count"] == 1
    assert info["below_lower_count"] == 0
    assert info["min_value"] == 1.0
    assert info["max_value"] == 100.0
    assert info["non_null_count"] == 21
    assert finding.evidence["method"] == "IQR"
    assert finding.evidence["iqr_multiplier"] == 1.5
    assert finding.severity is Severity.LOW  # 4.76% is in [1, 5)


def test_low_side_outlier(make_context):
    df = pd.DataFrame({"x": [-100.0] + [float(v) for v in range(1, 21)]})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["x"]
    assert info["below_lower_count"] == 1
    assert info["above_upper_count"] == 0
    assert info["lower_bound"] == -10.0
    assert info["upper_bound"] == 30.0


def test_no_outliers_returns_no_findings(make_context):
    df = pd.DataFrame({"x": [float(v) for v in range(1, 31)]})

    assert run(df, make_context(df)) == []


def test_value_exactly_on_the_bound_is_not_an_outlier(make_context):
    on_bound = with_outlier(31.0)    # upper bound is 31
    beyond = with_outlier(32.0)

    assert run(on_bound, make_context(on_bound)) == []
    assert len(run(beyond, make_context(beyond))) == 1


def test_multiple_columns_have_independent_statistics(make_context):
    df = pd.DataFrame(
        {
            "a": [float(v) for v in range(1, 21)] + [100.0],
            "clean": [float(v) for v in range(1, 22)],
            "b": [float(v) for v in range(1, 21)] + [-500.0],
        }
    )

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "b"]
    assert "clean" not in finding.evidence["per_column"]
    assert finding.evidence["columns_checked"] == 3
    assert finding.evidence["per_column"]["a"]["above_upper_count"] == 1
    assert finding.evidence["per_column"]["b"]["below_lower_count"] == 1


def test_integer_columns_are_checked(make_context):
    df = pd.DataFrame({"n": list(range(1, 21)) + [100]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"]["n"]["outlier_count"] == 1


# --- severity and configuration ---------------------------------------

def test_severity_follows_default_ladder(make_context):
    def severity(outliers: int, total: int) -> Severity:
        base = list(range(1, total - outliers + 1))
        extremes = [1_000_000 + i for i in range(outliers)]
        df = pd.DataFrame({"x": base + extremes})
        return run(df, make_context(df))[0].severity

    assert severity(1, 200) is Severity.INFO     # 0.5%
    assert severity(1, 100) is Severity.LOW      # 1.0% boundary
    assert severity(5, 100) is Severity.MEDIUM   # 5.0% boundary
    assert severity(10, 100) is Severity.HIGH    # 10.0% boundary


def test_iqr_multiplier_override_changes_bounds(make_context):
    config = dataclasses.replace(DiagnosticConfig(), outlier_iqr_multiplier=3.0)
    df = with_outlier(40.0)  # beyond 1.5 * IQR (31) but within 3 * IQR (46)

    assert len(run(df, make_context(df))) == 1
    assert run(df, make_context(df, config=config)) == []


def test_severity_follows_overridden_ladder(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), outlier_ladder=SeverityLadder(((0.0, Severity.CRITICAL),))
    )
    df = with_outlier(100.0)

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.CRITICAL


# --- missing values, infinities, insufficient data ---------------------

def test_missing_values_are_excluded_from_statistics(make_context):
    df = pd.DataFrame({"x": [float(v) for v in range(1, 21)] + [100.0] + [np.nan] * 5})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["x"]
    assert info["non_null_count"] == 21
    assert info["missing_count"] == 5
    assert info["outlier_percentage"] == 4.76  # over valid values, not 26 rows
    assert info["q1"] == 6.0


def test_infinite_values_are_excluded_and_not_counted_as_outliers(make_context):
    df = pd.DataFrame({"x": [float(v) for v in range(1, 21)] + [100.0, np.inf]})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["x"]
    assert info["non_finite_count"] == 1
    assert info["non_null_count"] == 21
    assert info["outlier_count"] == 1


def _skipped_reason(make_context, column_values) -> str:
    # A second column with a real outlier guarantees a finding exists,
    # so the skipped-columns evidence can be inspected.
    df = pd.DataFrame({"good": [float(v) for v in range(1, 21)] + [100.0], "probe": column_values})
    [finding] = run(df, make_context(df))
    return finding.evidence["skipped_columns"]["probe"]


def test_column_with_too_few_valid_values_is_skipped(make_context):
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] + [np.nan] * 12

    assert _skipped_reason(make_context, values) == "INSUFFICIENT_VALUES"


def test_entirely_missing_column_is_skipped(make_context):
    assert _skipped_reason(make_context, [np.nan] * 21) == "NO_VALID_VALUES"


def test_constant_column_is_skipped(make_context):
    assert _skipped_reason(make_context, [5.0] * 21) == "CONSTANT_COLUMN"


def test_binary_flag_column_is_skipped(make_context):
    assert _skipped_reason(make_context, [0, 1] * 10 + [0]) == "FEW_UNIQUE_VALUES"


def test_zero_iqr_column_is_skipped(make_context):
    # Mostly zeros with a few distinct values: Q1 == Q3 == 0.
    values = [0.0] * 80 + [float(v) for v in range(1, 21)]
    good = [float(v) for v in range(1, 21)] + [100.0] + [np.nan] * 79
    df = pd.DataFrame({"good": good, "probe": values})

    [finding] = run(df, make_context(df))

    assert finding.evidence["skipped_columns"]["probe"] == "ZERO_IQR"
    assert "probe" not in finding.evidence["per_column"]


def test_columns_without_any_eligible_data_return_no_findings(make_context):
    df = pd.DataFrame({"const": [5.0] * 30, "flag": [0, 1] * 15, "empty": [np.nan] * 30})

    assert run(df, make_context(df)) == []


# --- small, empty, target ----------------------------------------------

def test_small_dataset_is_skipped(make_context):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1000.0]})

    assert run(df, make_context(df)) == []


def test_single_row_dataset(make_context):
    df = pd.DataFrame({"x": [5.0]})

    assert run(df, make_context(df)) == []


def test_empty_dataset_returns_no_findings(make_context):
    assert run(pd.DataFrame(columns=["x"]), make_context(pd.DataFrame(columns=["x"]))) == []
    assert run(pd.DataFrame(), make_context(pd.DataFrame())) == []


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"x": [float(v) for v in range(1, 21)] + [100.0], "y": [float(v) for v in range(1, 21)] + [100.0]})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.affected_columns == ["x"]


def test_non_numeric_and_boolean_columns_are_ignored(make_context):
    df = pd.DataFrame({"text": ["a", "b"] * 15, "flag": [True, False] * 15})

    assert run(df, make_context(df)) == []


# --- structure and immutability ----------------------------------------

def test_finding_follows_m51_structure(make_context):
    df = with_outlier(100.0)

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.DATA_QUALITY
    assert finding.title
    assert "Potential" in finding.message
    json.dumps(finding.evidence)
    info = finding.evidence["per_column"]["x"]
    assert type(info["outlier_count"]) is int
    assert type(info["q1"]) is float


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = with_outlier(100.0)
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)