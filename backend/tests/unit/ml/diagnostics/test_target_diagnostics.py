import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.target import TargetDiagnostic


def run(df, context):
    return TargetDiagnostic().diagnose(df, context)


def codes(findings) -> list[str]:
    return [f.issue_code for f in findings]


# --- target selection ---------------------------------------------------

def test_target_requires_target_flag():
    assert TargetDiagnostic.requires_target is True


def test_no_target_selected_returns_no_findings(make_context):
    df = pd.DataFrame({"a": [1, 2, 3]})

    assert run(df, make_context(df)) == []


def test_missing_target_column_returns_structured_finding(make_context):
    df = pd.DataFrame({"age": [1, 2, 3], "income": [4, 5, 6]})

    [finding] = run(df, make_context(df, target_column="churn"))

    assert finding.issue_code == "TARGET_NOT_FOUND"
    assert finding.category is Category.TARGET
    assert finding.severity is Severity.CRITICAL
    assert finding.affected_columns == []
    assert finding.evidence["target_column"] == "churn"
    assert finding.evidence["available_columns"] == ["age", "income"]
    assert finding.evidence["column_count"] == 2
    assert "churn" in finding.message


def test_missing_target_column_is_reported_even_for_empty_dataset(make_context):
    df = pd.DataFrame(columns=["a", "b"])

    assert codes(run(df, make_context(df, target_column="churn"))) == ["TARGET_NOT_FOUND"]
    assert codes(run(pd.DataFrame(), make_context(pd.DataFrame(), target_column="y"))) == ["TARGET_NOT_FOUND"]


def test_target_name_is_case_sensitive(make_context):
    df = pd.DataFrame({"Churn": [0, 1, 0, 1]})

    assert codes(run(df, make_context(df, target_column="churn"))) == ["TARGET_NOT_FOUND"]


# --- missing target values ---------------------------------------------

def test_valid_target_returns_no_findings(make_context):
    df = pd.DataFrame({"churn": [0, 1, 0, 1, 1, 0]})

    assert run(df, make_context(df, target_column="churn")) == []


def test_target_with_missing_values(make_context):
    df = pd.DataFrame({"churn": [0.0, 1.0, np.nan, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]})

    [finding] = run(df, make_context(df, target_column="churn"))

    assert finding.issue_code == "TARGET_MISSING"
    assert finding.category is Category.TARGET
    assert finding.affected_columns == ["churn"]
    assert finding.evidence == {
        "target_column": "churn",
        "row_count": 10,
        "missing_count": 1,
        "missing_percentage": 10.0,
        "non_null_count": 9,
    }
    assert finding.severity is Severity.HIGH  # 10% is in [10, 50)


def test_target_missing_severity_follows_default_ladder(make_context):
    def severity(missing: int, total: int) -> Severity:
        df = pd.DataFrame({"y": [np.nan] * missing + [0.0, 1.0] * ((total - missing) // 2)})
        return run(df, make_context(df, target_column="y"))[0].severity

    assert severity(1, 201) is Severity.LOW        # ~0.5%
    assert severity(2, 100) is Severity.MEDIUM     # 2%
    assert severity(20, 100) is Severity.HIGH      # 20%
    assert severity(60, 100) is Severity.CRITICAL  # 60%


def test_entirely_missing_target(make_context):
    df = pd.DataFrame({"x": [1, 2, 3], "y": [np.nan, np.nan, np.nan]})

    findings = run(df, make_context(df, target_column="y"))

    assert codes(findings) == ["TARGET_MISSING"]  # no single-class / cardinality noise
    assert findings[0].severity is Severity.CRITICAL
    assert findings[0].evidence["missing_percentage"] == 100.0
    assert findings[0].evidence["non_null_count"] == 0


# --- single class / value ----------------------------------------------

def test_single_class_classification_target(make_context):
    df = pd.DataFrame({"y": [0, 0, 0, 0, 0]})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.issue_code == "TARGET_SINGLE_CLASS"
    assert finding.severity is Severity.CRITICAL
    assert finding.evidence == {
        "target_column": "y",
        "target_task": "classification",
        "unique_count": 1,
        "only_value": "0",
        "non_null_count": 5,
        "missing_count": 0,
    }


def test_single_text_class(make_context):
    df = pd.DataFrame({"y": ["yes"] * 5})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.evidence["only_value"] == "yes"


def test_constant_regression_target_is_also_single_value(make_context):
    df = pd.DataFrame({"y": [2.5, 2.5, 2.5]})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.issue_code == "TARGET_SINGLE_CLASS"
    assert finding.evidence["target_task"] == "regression"


def test_single_value_plus_missing_gives_both_findings(make_context):
    df = pd.DataFrame({"y": [1.0, 1.0, np.nan, 1.0]})

    findings = run(df, make_context(df, target_column="y"))

    assert sorted(codes(findings)) == ["TARGET_MISSING", "TARGET_SINGLE_CLASS"]
    single = next(f for f in findings if f.issue_code == "TARGET_SINGLE_CLASS")
    assert single.evidence["missing_count"] == 1
    assert single.evidence["non_null_count"] == 3


def test_two_class_target_is_not_single_class(make_context):
    df = pd.DataFrame({"y": [0, 1, 0]})

    assert run(df, make_context(df, target_column="y")) == []


# --- regression and text targets ---------------------------------------

def test_regression_target_gets_no_classification_findings(make_context):
    df = pd.DataFrame({"y": [1.5, 2.25, 3.1, 4.8, 5.0, 6.2]})

    assert run(df, make_context(df, target_column="y")) == []


def test_numeric_target_with_many_values_is_never_high_cardinality(make_context):
    df = pd.DataFrame({"y": list(range(500))})

    assert run(df, make_context(df, target_column="y")) == []


def test_text_target_with_too_many_values_is_flagged(make_context):
    df = pd.DataFrame({"y": [f"label{i}" for i in range(60)]})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.issue_code == "TARGET_HIGH_CARDINALITY"
    assert finding.severity is Severity.HIGH
    assert finding.evidence["unique_count"] == 60
    assert finding.evidence["cardinality_ratio"] == 1.0
    assert finding.evidence["classification_max_unique_values"] == 20


def test_text_target_at_the_limit_is_not_flagged(make_context):
    df = pd.DataFrame({"y": [f"label{i % 20}" for i in range(100)]})

    assert run(df, make_context(df, target_column="y")) == []


# --- empty datasets -----------------------------------------------------

def test_empty_dataset_with_existing_target_returns_no_findings(make_context):
    df = pd.DataFrame({"y": pd.Series([], dtype="float64")})

    assert run(df, make_context(df, target_column="y")) == []


# --- structure and immutability ----------------------------------------

def test_every_finding_follows_m51_structure(make_context):
    frames = [
        (pd.DataFrame({"a": [1, 2]}), "missing_col"),
        (pd.DataFrame({"y": [1.0, np.nan, 1.0]}), "y"),
        (pd.DataFrame({"y": [f"l{i}" for i in range(60)]}), "y"),
    ]
    seen = set()
    for df, target in frames:
        for finding in run(df, make_context(df, target_column=target)):
            seen.add(finding.issue_code)
            assert isinstance(finding, DiagnosticFinding)
            assert isinstance(finding.severity, Severity)
            assert finding.category is Category.TARGET
            assert finding.title and finding.message
            json.dumps(finding.evidence)

    assert seen == {
        "TARGET_NOT_FOUND", "TARGET_MISSING", "TARGET_SINGLE_CLASS", "TARGET_HIGH_CARDINALITY",
    }


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = pd.DataFrame({"x": [1, 2, 3], "y": [1.0, np.nan, 1.0]})
    before = df.copy(deep=True)

    run(df, make_context(df, target_column="y"))

    assert df.equals(before)