import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.duplicates import DuplicateDiagnostic
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity


def run(df, context):
    return DuplicateDiagnostic().diagnose(df, context)


def test_no_duplicates_returns_no_findings(make_context):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    assert run(df, make_context(df)) == []


def test_single_repeated_row_counts_and_percentage(make_context):
    df = pd.DataFrame({"a": [1, 2, 3, 4, 1], "b": ["w", "x", "y", "z", "w"]})

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "DUPLICATE_ROWS"
    assert finding.evidence["row_count"] == 5
    assert finding.evidence["duplicate_count"] == 1
    assert finding.evidence["duplicate_percentage"] == 20.0
    assert finding.evidence["unique_row_count"] == 4
    assert finding.evidence["rows_involved_in_duplicates"] == 2
    assert finding.evidence["duplicate_group_count"] == 1


def test_counting_convention_triple_occurrence(make_context):
    # One record appears 3 times: 2 redundant occurrences, 3 rows involved.
    df = pd.DataFrame({"a": [1, 1, 1, 2, 3], "b": ["x", "x", "x", "y", "z"]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["duplicate_count"] == 2
    assert finding.evidence["duplicate_percentage"] == 40.0
    assert finding.evidence["rows_involved_in_duplicates"] == 3
    assert finding.evidence["duplicate_group_count"] == 1
    assert finding.evidence["unique_row_count"] == 3


def test_two_duplicated_records(make_context):
    df = pd.DataFrame({"a": [1, 1, 2, 2, 3, 4]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["duplicate_count"] == 2
    assert finding.evidence["rows_involved_in_duplicates"] == 4
    assert finding.evidence["duplicate_group_count"] == 2


def test_all_rows_identical(make_context):
    df = pd.DataFrame({"a": [7, 7, 7, 7]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["duplicate_count"] == 3
    assert finding.evidence["duplicate_percentage"] == 75.0
    assert finding.evidence["unique_row_count"] == 1


def test_rows_with_identical_missing_values_are_duplicates(make_context):
    df = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": ["x", "y", "y"]})

    [finding] = run(df, make_context(df))

    assert finding.evidence["duplicate_count"] == 1


def test_target_column_is_part_of_the_row(make_context):
    # Same features, different target -> NOT duplicates.
    df = pd.DataFrame({"a": [1, 1], "churn": [0, 1]})

    assert run(df, make_context(df, target_column="churn")) == []


def test_severity_follows_default_ladder(make_context):
    def severity_for(duplicates: int, total: int) -> Severity:
        values = list(range(total - duplicates)) + [0] * duplicates
        df = pd.DataFrame({"a": values})
        return run(df, make_context(df))[0].severity

    assert severity_for(1, 100) is Severity.LOW      # 1%
    assert severity_for(10, 100) is Severity.MEDIUM  # 10%
    assert severity_for(25, 100) is Severity.HIGH    # 25%


def test_severity_follows_overridden_config(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), duplicate_ladder=SeverityLadder(((0.0, Severity.CRITICAL),))
    )
    df = pd.DataFrame({"a": [1, 1]})

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.CRITICAL


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert run(df, make_context(df)) == []


def test_dataset_without_columns_returns_no_findings(make_context):
    df = pd.DataFrame()

    assert run(df, make_context(df)) == []


def test_finding_follows_m51_structure(make_context):
    df = pd.DataFrame({"a": [1, 1, 2]})

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.DATA_QUALITY
    assert finding.affected_columns == []
    assert "Potential" in finding.message
    assert "counting_convention" in finding.evidence
    json.dumps(finding.evidence)
    assert type(finding.evidence["duplicate_count"]) is int


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]}, index=[10, 20, 30])
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)
    assert list(df.index) == [10, 20, 30]