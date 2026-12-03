import dataclasses
import json

import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.class_imbalance import ClassImbalanceDiagnostic
from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity


def run(df, context):
    return ClassImbalanceDiagnostic().diagnose(df, context)


def split(majority: int, minority: int, labels=(0, 1)) -> pd.DataFrame:
    return pd.DataFrame({"y": [labels[0]] * majority + [labels[1]] * minority})


def test_requires_target_flag():
    assert ClassImbalanceDiagnostic.requires_target is True


# --- balanced vs imbalanced --------------------------------------------

def test_balanced_target_returns_no_findings(make_context):
    df = split(50, 50)

    assert run(df, make_context(df, target_column="y")) == []


def test_imbalanced_target_with_full_evidence(make_context):
    df = split(94, 6)

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.issue_code == "CLASS_IMBALANCE"
    assert finding.category is Category.TARGET
    assert finding.affected_columns == ["y"]
    assert finding.severity is Severity.MEDIUM  # 15.67 is in [9, 19)
    ev = finding.evidence
    assert ev["target_column"] == "y"
    assert ev["target_task"] == "classification"
    assert ev["class_count"] == 2
    assert ev["non_null_count"] == 100
    assert ev["missing_count"] == 0
    assert ev["imbalance_ratio"] == 15.67
    assert ev["threshold_ratio"] == 3.0
    assert ev["majority_class"] == {"class": "0", "count": 94, "proportion": 0.94, "percentage": 94.0}
    assert ev["minority_class"] == {"class": "1", "count": 6, "proportion": 0.06, "percentage": 6.0}
    assert ev["class_distribution"] == [
        {"class": "0", "count": 94, "proportion": 0.94, "percentage": 94.0},
        {"class": "1", "count": 6, "proportion": 0.06, "percentage": 6.0},
    ]
    assert "Potential" in finding.message


def test_threshold_boundaries(make_context):
    at = split(75, 25)      # ratio 3.0 -> flagged
    below = split(74, 26)   # ratio 2.85 -> not flagged

    assert len(run(at, make_context(at, target_column="y"))) == 1
    assert run(below, make_context(below, target_column="y")) == []


def test_severity_follows_default_ladder(make_context):
    def severity(majority: int, minority: int) -> Severity:
        df = split(majority, minority)
        return run(df, make_context(df, target_column="y"))[0].severity

    assert severity(75, 25) is Severity.LOW        # 3:1
    assert severity(90, 10) is Severity.MEDIUM     # 9:1
    assert severity(95, 5) is Severity.HIGH        # 19:1
    assert severity(99, 1) is Severity.CRITICAL    # 99:1


def test_severity_follows_overridden_ladder(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), imbalance_ladder=SeverityLadder(((1.5, Severity.HIGH),))
    )
    df = split(60, 40)

    [finding] = run(df, make_context(df, target_column="y", config=config))

    assert finding.severity is Severity.HIGH


# --- classes and labels -------------------------------------------------

def test_multiclass_target_uses_majority_over_minority(make_context):
    df = pd.DataFrame({"y": ["a"] * 80 + ["b"] * 15 + ["c"] * 5})

    [finding] = run(df, make_context(df, target_column="y"))

    ev = finding.evidence
    assert ev["class_count"] == 3
    assert ev["majority_class"]["class"] == "a"
    assert ev["minority_class"]["class"] == "c"
    assert ev["imbalance_ratio"] == 16.0
    assert [c["class"] for c in ev["class_distribution"]] == ["a", "b", "c"]
    assert sum(c["count"] for c in ev["class_distribution"]) == 100


def test_float_target_with_missing_uses_integer_labels(make_context):
    df = pd.DataFrame({"y": [0.0] * 90 + [1.0] * 10 + [np.nan] * 5})

    [finding] = run(df, make_context(df, target_column="y"))

    assert [c["class"] for c in finding.evidence["class_distribution"]] == ["0", "1"]


def test_boolean_target(make_context):
    df = pd.DataFrame({"y": [True] * 90 + [False] * 10})

    [finding] = run(df, make_context(df, target_column="y"))

    assert finding.evidence["majority_class"]["class"] == "True"


def test_ties_are_ordered_by_label(make_context):
    config = dataclasses.replace(
        DiagnosticConfig(), imbalance_ladder=SeverityLadder(((1.0, Severity.LOW),))
    )
    df = pd.DataFrame({"y": ["b", "a"] * 5})

    [finding] = run(df, make_context(df, target_column="y", config=config))

    assert finding.evidence["majority_class"]["class"] == "a"
    assert finding.evidence["minority_class"]["class"] == "b"
    assert finding.evidence["imbalance_ratio"] == 1.0


# --- missing target values ---------------------------------------------

def test_missing_target_values_are_not_a_class(make_context):
    df = pd.DataFrame({"y": ["a"] * 90 + ["b"] * 10 + [np.nan] * 100})

    [finding] = run(df, make_context(df, target_column="y"))

    ev = finding.evidence
    assert ev["non_null_count"] == 100
    assert ev["missing_count"] == 100
    assert ev["class_count"] == 2
    assert ev["majority_class"]["proportion"] == 0.9  # of labelled rows, not of 200
    assert ev["imbalance_ratio"] == 9.0


# --- targets that must be skipped --------------------------------------

def test_regression_target_is_skipped(make_context):
    df = pd.DataFrame({"y": [1.5 + 0.37 * i for i in range(100)]})

    assert run(df, make_context(df, target_column="y")) == []


def test_whole_number_regression_target_is_skipped(make_context):
    df = pd.DataFrame({"y": list(range(100))})  # 100 distinct -> regression

    context = make_context(df, target_column="y")

    assert context.target_task == "regression"
    assert run(df, context) == []


def test_unknown_task_is_skipped(make_context):
    df = pd.DataFrame({"y": [f"label{i}" for i in range(60)]})

    context = make_context(df, target_column="y")

    assert context.target_task is None
    assert run(df, context) == []


def test_single_class_target_is_left_to_target_diagnostic(make_context):
    df = pd.DataFrame({"y": [0] * 50})

    assert run(df, make_context(df, target_column="y")) == []


def test_entirely_missing_target_is_skipped(make_context):
    df = pd.DataFrame({"y": [np.nan] * 20})

    assert run(df, make_context(df, target_column="y")) == []


def test_no_target_selected_is_skipped(make_context):
    df = split(94, 6)

    assert run(df, make_context(df)) == []


def test_missing_target_column_is_skipped(make_context):
    df = split(94, 6)

    assert run(df, make_context(df, target_column="nope")) == []


def test_empty_dataset_is_skipped(make_context):
    df = pd.DataFrame({"y": pd.Series([], dtype="int64")})

    assert run(df, make_context(df, target_column="y")) == []


# --- structure and immutability ----------------------------------------

def test_finding_follows_m51_structure(make_context):
    df = split(94, 6)

    [finding] = run(df, make_context(df, target_column="y"))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.title
    json.dumps(finding.evidence)
    assert type(finding.evidence["majority_class"]["count"]) is int
    assert type(finding.evidence["imbalance_ratio"]) is float


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = split(94, 6)
    before = df.copy(deep=True)

    run(df, make_context(df, target_column="y"))

    assert df.equals(before)