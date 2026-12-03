import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.cardinality import CardinalityDiagnostic
from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity


def run(df, context):
    return CardinalityDiagnostic().diagnose(df, context)


def categorical(rows: int, distinct: int, name: str = "branch") -> pd.DataFrame:
    return pd.DataFrame({name: [f"v{i % distinct}" for i in range(rows)]})


def test_flags_column_above_threshold_with_evidence(make_context):
    df = categorical(rows=200, distinct=60)

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "HIGH_CARDINALITY"
    assert finding.affected_columns == ["branch"]
    assert finding.evidence["per_column"]["branch"] == {
        "unique_count": 60,
        "non_null_count": 200,
        "missing_count": 0,
        "cardinality_ratio": 0.3,
        "rows_per_category": 3.33,
    }
    assert finding.evidence["threshold_unique_count"] == 50
    assert finding.evidence["max_unique_column"] == "branch"
    assert finding.severity is Severity.LOW


def test_column_exactly_at_threshold_is_flagged(make_context):
    df = categorical(rows=200, distinct=50)

    assert len(run(df, make_context(df))) == 1


def test_column_below_threshold_is_not_flagged(make_context):
    df = categorical(rows=200, distinct=49)

    assert run(df, make_context(df)) == []


def test_severity_ladder(make_context):
    medium = categorical(rows=1000, distinct=200)
    high = categorical(rows=5000, distinct=1000)

    assert run(medium, make_context(medium))[0].severity is Severity.MEDIUM
    assert run(high, make_context(high))[0].severity is Severity.HIGH


def test_id_like_column_is_left_to_the_id_check(make_context):
    df = categorical(rows=100, distinct=100)  # ratio 1.0

    assert run(df, make_context(df)) == []


def test_ratio_boundary_with_id_threshold(make_context):
    below = categorical(rows=100, distinct=94)   # 0.94 -> high cardinality
    at = categorical(rows=100, distinct=95)      # 0.95 -> ID territory

    assert len(run(below, make_context(below))) == 1
    assert run(at, make_context(at)) == []


def test_numeric_columns_are_not_checked(make_context):
    df = pd.DataFrame({"amount": [float(i) for i in range(300)] * 2})

    assert run(df, make_context(df)) == []


def test_missing_values_are_not_a_category(make_context):
    values = [f"v{i % 60}" for i in range(100)] + [np.nan] * 100
    df = pd.DataFrame({"branch": values})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["branch"]
    assert info["unique_count"] == 60
    assert info["non_null_count"] == 100
    assert info["missing_count"] == 100
    assert info["cardinality_ratio"] == 0.6


def test_multiple_columns_and_largest_is_reported(make_context):
    df = pd.DataFrame(
        {
            "a": [f"a{i % 60}" for i in range(300)],
            "low": ["x", "y", "z"] * 100,
            "b": [f"b{i % 120}" for i in range(300)],
        }
    )

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["a", "b"]
    assert finding.evidence["max_unique_count"] == 120
    assert finding.evidence["max_unique_column"] == "b"


def test_small_dataset_is_not_flagged(make_context):
    df = categorical(rows=30, distinct=10)

    assert run(df, make_context(df)) == []


def test_lowered_threshold_flags_small_dataset(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), high_cardinality_ladder=SeverityLadder(((5, Severity.MEDIUM),))
    )
    df = categorical(rows=40, distinct=8)

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.MEDIUM


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"feature": ["a", "b"] * 100, "label": [f"c{i % 60}" for i in range(200)]})

    assert run(df, make_context(df, target_column="label")) == []


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert run(df, make_context(df)) == []
    assert run(pd.DataFrame(), make_context(pd.DataFrame())) == []


def test_finding_follows_m51_structure(make_context):
    df = categorical(rows=200, distinct=60)

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.COLUMN_STRUCTURE
    assert "Potential" in finding.message
    json.dumps(finding.evidence)
    assert type(finding.evidence["per_column"]["branch"]["unique_count"]) is int


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = categorical(rows=200, distinct=60)
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)