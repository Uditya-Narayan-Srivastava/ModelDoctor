import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.constant_columns import ConstantColumnDiagnostic
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity


def run(df, context):
    return ConstantColumnDiagnostic().diagnose(df, context)


def test_single_constant_column(make_context):
    df = pd.DataFrame({"country": ["India"] * 4, "age": [1, 2, 3, 4]})

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "CONSTANT_COLUMN"
    assert finding.affected_columns == ["country"]
    assert finding.evidence["per_column"]["country"] == {
        "unique_count": 1,
        "constant_value": "India",
        "non_null_count": 4,
        "missing_count": 0,
    }
    assert finding.severity is Severity.MEDIUM


def test_no_constant_columns_returns_no_findings(make_context):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})

    assert run(df, make_context(df)) == []


def test_multiple_constant_and_nonconstant_columns(make_context):
    df = pd.DataFrame(
        {
            "a": ["k", "k", "k"],
            "b": [1, 2, 3],
            "c": [5, 5, 5],
            "d": [True, True, True],
            "e": ["x", "y", "x"],
        }
    )

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "c", "d"]  # dataset order
    assert set(finding.evidence["per_column"]) == {"a", "c", "d"}
    assert finding.evidence["per_column"]["c"]["constant_value"] == "5"


def test_missing_values_are_not_counted_as_a_distinct_value(make_context):
    df = pd.DataFrame({"a": [1.0, 1.0, np.nan, 1.0], "b": [1, 2, 3, 4]})

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a"]
    info = finding.evidence["per_column"]["a"]
    assert info["unique_count"] == 1
    assert info["non_null_count"] == 3
    assert info["missing_count"] == 1


def test_column_with_two_values_plus_missing_is_not_constant(make_context):
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 1.0]})

    assert run(df, make_context(df)) == []


def test_entirely_missing_column_is_not_reported_as_constant(make_context):
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1, 2, 3]})

    assert run(df, make_context(df)) == []


def test_entirely_missing_column_does_not_hide_a_real_constant_column(make_context):
    df = pd.DataFrame({"empty": [np.nan, np.nan], "const": ["x", "x"]})

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["const"]


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"feature": [1, 1, 1], "churn": [0, 0, 0]})

    [finding] = run(df, make_context(df, target_column="churn"))

    assert finding.affected_columns == ["feature"]


def test_one_row_dataset_makes_every_column_constant(make_context):
    # Documented behaviour: with a single row each column has one distinct value.
    df = pd.DataFrame({"a": [1], "b": ["x"]})

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "b"]


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert run(df, make_context(df)) == []


def test_dataset_without_columns_returns_no_findings(make_context):
    df = pd.DataFrame()

    assert run(df, make_context(df)) == []


def test_severity_follows_overridden_config(make_context):
    config = dataclasses.replace(DiagnosticConfig(), constant_column_severity="HIGH")
    df = pd.DataFrame({"a": [1, 1]})

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.HIGH


def test_long_constant_value_is_truncated(make_context):
    config = dataclasses.replace(DiagnosticConfig(), max_string_length=10)
    df = pd.DataFrame({"a": ["x" * 50] * 2})

    [finding] = run(df, make_context(df, config=config))

    assert len(finding.evidence["per_column"]["a"]["constant_value"]) == 10


def test_finding_follows_m51_structure(make_context):
    df = pd.DataFrame({"a": [1, 1]})

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.COLUMN_STRUCTURE
    assert finding.title
    json.dumps(finding.evidence)
    assert type(finding.evidence["per_column"]["a"]["non_null_count"]) is int
    assert isinstance(finding.evidence["per_column"]["a"]["constant_value"], str)


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = pd.DataFrame({"a": [1, 1, np.nan], "b": ["x", "y", "z"]})
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)