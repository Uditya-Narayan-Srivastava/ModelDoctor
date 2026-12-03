import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.missing_values import MissingValueDiagnostic


def run(df, context):
    return MissingValueDiagnostic().diagnose(df, context)


def test_no_missing_values_returns_no_findings(make_context):
    df = pd.DataFrame({"age": [1, 2, 3], "city": ["a", "b", "c"]})

    assert run(df, make_context(df)) == []


def test_missing_values_in_one_column_with_counts_and_percentages(make_context):
    df = pd.DataFrame({"age": range(10), "income": [1.0] * 9 + [np.nan]})

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "MISSING_VALUES"
    assert finding.affected_columns == ["income"]
    assert finding.evidence["per_column"] == {
        "income": {"missing_count": 1, "missing_percentage": 10.0}
    }
    assert finding.evidence["row_count"] == 10
    assert finding.evidence["total_missing_cells"] == 1
    assert finding.evidence["max_missing_column"] == "income"
    assert finding.severity is Severity.MEDIUM  # 10% is in [5, 20)


def test_missing_values_in_multiple_columns(make_context):
    df = pd.DataFrame(
        {
            "a": [1, np.nan, 3, 4],
            "b": [np.nan, np.nan, 3, 4],
            "c": ["x", "y", "z", "w"],
        }
    )

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "b"]
    assert finding.evidence["per_column"]["a"] == {"missing_count": 1, "missing_percentage": 25.0}
    assert finding.evidence["per_column"]["b"] == {"missing_count": 2, "missing_percentage": 50.0}
    assert "c" not in finding.evidence["per_column"]
    assert finding.evidence["total_missing_cells"] == 3
    assert finding.evidence["max_missing_column"] == "b"
    assert finding.evidence["max_missing_percentage"] == 50.0


def test_rows_with_missing_counts_each_row_once(make_context):
    df = pd.DataFrame({"a": [np.nan, np.nan, 3, 4], "b": [np.nan, 2, np.nan, 4]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["total_missing_cells"] == 4
    assert finding.evidence["rows_with_missing_values"] == 3
    assert finding.evidence["rows_with_missing_percentage"] == 75.0


def test_percentage_is_rounded_to_two_decimals(make_context):
    df = pd.DataFrame({"a": [np.nan] + [1.0] * 5})  # 1 of 6

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"]["a"]["missing_percentage"] == 16.67


def test_severity_follows_default_ladder(make_context):
    def severity_for(missing: int, total: int) -> Severity:
        df = pd.DataFrame({"a": [np.nan] * missing + [1.0] * (total - missing)})
        return run(df, make_context(df))[0].severity

    assert severity_for(1, 100) is Severity.LOW        # 1%
    assert severity_for(5, 100) is Severity.MEDIUM     # 5% boundary
    assert severity_for(25, 100) is Severity.HIGH      # 25%
    assert severity_for(60, 100) is Severity.CRITICAL  # 60%


def test_entirely_missing_column_is_critical(make_context):
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1, 2, 3]})

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a"]
    assert finding.evidence["per_column"]["a"]["missing_percentage"] == 100.0
    assert finding.severity is Severity.CRITICAL


def test_severity_follows_overridden_config(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), missing_value_ladder=SeverityLadder(((0.0, Severity.INFO),))
    )
    df = pd.DataFrame({"a": [np.nan, 1.0]})

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.INFO


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"age": [1, 2, 3], "churn": [0, np.nan, 1]})

    assert run(df, make_context(df, target_column="churn")) == []

    df2 = pd.DataFrame({"age": [1, np.nan, 3], "churn": [0, np.nan, 1]})
    [finding] = run(df2, make_context(df2, target_column="churn"))
    assert finding.affected_columns == ["age"]
    assert "churn" not in finding.evidence["per_column"]


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert run(df, make_context(df)) == []


def test_dataset_without_columns_returns_no_findings(make_context):
    df = pd.DataFrame()

    assert run(df, make_context(df)) == []


def test_finding_follows_m51_structure(make_context):
    df = pd.DataFrame({"a": [np.nan, 1.0]})

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.DATA_QUALITY
    assert finding.title
    assert "Potential" in finding.message
    json.dumps(finding.evidence)  # evidence must be JSON-serialisable
    assert type(finding.evidence["per_column"]["a"]["missing_count"]) is int


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = pd.DataFrame({"a": [np.nan, 1.0, 2.0], "b": ["x", None, "z"]})
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)
    assert list(df.columns) == list(before.columns)