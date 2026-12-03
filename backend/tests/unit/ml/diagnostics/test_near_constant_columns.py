import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.near_constant import NearConstantColumnDiagnostic


def run(df, context):
    return NearConstantColumnDiagnostic().diagnose(df, context)


def dominated(dominant: int, others: int) -> pd.DataFrame:
    return pd.DataFrame({"status": ["active"] * dominant + ["closed"] * others})


def test_flags_column_above_threshold_with_evidence(make_context):
    df = dominated(96, 4)

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "NEAR_CONSTANT_COLUMN"
    assert finding.affected_columns == ["status"]
    assert finding.evidence["per_column"]["status"] == {
        "dominant_value": "active",
        "dominant_count": 96,
        "proportion": 0.96,
        "percentage": 96.0,
        "other_value_count": 4,
        "unique_count": 2,
        "non_null_count": 100,
        "missing_count": 0,
    }
    assert finding.evidence["threshold_proportion"] == 0.95
    assert finding.evidence["max_proportion_column"] == "status"
    assert finding.severity is Severity.LOW


def test_column_exactly_at_threshold_is_flagged(make_context):
    df = dominated(95, 5)

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"]["status"]["proportion"] == 0.95


def test_column_below_threshold_is_not_flagged(make_context):
    df = dominated(94, 6)

    assert run(df, make_context(df)) == []


def test_severity_is_medium_at_099(make_context):
    df = dominated(99, 1)

    [finding] = run(df, make_context(df))

    assert finding.severity is Severity.MEDIUM


def test_genuinely_constant_column_is_not_near_constant(make_context):
    df = pd.DataFrame({"country": ["India"] * 100})

    assert run(df, make_context(df)) == []


def test_missing_values_are_excluded_from_the_denominator(make_context):
    # 19 'a', 1 'b', 80 missing -> 19 / 20 non-missing = 0.95, not 19 / 100.
    df = pd.DataFrame({"c": ["a"] * 19 + ["b"] + [np.nan] * 80})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["c"]
    assert info["proportion"] == 0.95
    assert info["non_null_count"] == 20
    assert info["missing_count"] == 80


def test_one_value_plus_missing_is_constant_not_near_constant(make_context):
    df = pd.DataFrame({"c": ["a"] * 10 + [np.nan] * 90})

    assert run(df, make_context(df)) == []


def test_entirely_missing_column_is_ignored(make_context):
    df = pd.DataFrame({"c": [np.nan] * 50})

    assert run(df, make_context(df)) == []


def test_numeric_column_is_checked_too(make_context):
    df = pd.DataFrame({"flag": [0] * 97 + [1, 2, 3]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"]["flag"]["dominant_value"] == "0"


def test_multiple_columns_listed_in_dataset_order(make_context):
    df = pd.DataFrame(
        {
            "a": ["x"] * 97 + ["y"] * 3,
            "ok": ["p", "q"] * 50,
            "b": ["z"] * 99 + ["w"],
        }
    )

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "b"]
    assert finding.evidence["max_proportion_column"] == "b"
    assert finding.evidence["max_proportion"] == 0.99
    assert finding.severity is Severity.MEDIUM


def test_small_dataset_cannot_reach_default_threshold(make_context):
    df = pd.DataFrame({"c": ["a"] * 9 + ["b"]})  # 0.9 < 0.95

    assert run(df, make_context(df)) == []


def test_tiny_datasets_are_handled(make_context):
    two_rows = pd.DataFrame({"c": ["a", "b"]})
    one_row = pd.DataFrame({"c": ["a"]})

    assert run(two_rows, make_context(two_rows)) == []
    assert run(one_row, make_context(one_row)) == []  # constant, not near-constant


def test_small_dataset_flagged_when_threshold_is_lowered(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), near_constant_ladder=SeverityLadder(((0.8, Severity.HIGH),))
    )
    df = pd.DataFrame({"c": ["a"] * 9 + ["b"]})

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.HIGH
    assert finding.evidence["threshold_proportion"] == 0.8


def test_tie_for_dominant_value_is_deterministic(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), near_constant_ladder=SeverityLadder(((0.5, Severity.LOW),))
    )
    df = pd.DataFrame({"c": ["b", "a"] * 5})

    [finding] = run(df, make_context(df, config=config))

    assert finding.evidence["per_column"]["c"]["dominant_value"] == "a"


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"feature": ["a", "b"] * 50, "churn": [0] * 98 + [1, 1]})

    assert run(df, make_context(df, target_column="churn")) == []


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert run(df, make_context(df)) == []
    assert run(pd.DataFrame(), make_context(pd.DataFrame())) == []


def test_finding_follows_m51_structure(make_context):
    df = dominated(96, 4)

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.COLUMN_STRUCTURE
    assert "Potential" in finding.message
    json.dumps(finding.evidence)
    assert type(finding.evidence["per_column"]["status"]["dominant_count"]) is int


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = dominated(96, 4)
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)