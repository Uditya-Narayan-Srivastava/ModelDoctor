import dataclasses
import hashlib

import numpy as np
import pandas as pd
import pytest

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.context_builder import build_context
from app.ml.dataset.diagnostics.engine import DatasetDiagnosticEngine, default_diagnostics
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, DiagnosticReport, Severity
from app.ml.dataset.exceptions import DiagnosticInputError
from app.ml.dataset.loader import DatasetLoader

DATA_ISSUE_CODES = {
    "MISSING_VALUES",
    "DUPLICATE_ROWS",
    "CONSTANT_COLUMN",
    "NEAR_CONSTANT_COLUMN",
    "HIGH_CARDINALITY",
    "POTENTIAL_ID_COLUMN",
    "NUMERICAL_OUTLIERS",
}


def problem_dataset() -> pd.DataFrame:
    """
    200 rows built to trigger every dataset-level check and class imbalance:
    ID column, missing + outlying income, constant country, near-constant
    status, high-cardinality branch, 8 duplicated rows, and a 94/6 target.
    """
    rows = []
    for i in range(192):
        income = 30000.0 + ((i * 37) % 40) * 1000
        if i in (60, 120, 180):
            income = 900000.0            # outliers
        elif i % 16 == 3:
            income = np.nan              # missing
        rows.append(
            {
                "applicant_id": f"APP-{i:04d}",
                "age": 20 + (i * 7) % 45,
                "income": income,
                "country": "India",
                "status": "closed" if i in (50, 100, 150, 175) else "active",
                "branch": f"BR-{i % 60:03d}",
                "default_status": 1 if 100 <= i < 112 else 0,
            }
        )
    rows += rows[:8]                     # 8 duplicated rows
    return pd.DataFrame(rows)


def clean_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20 + (i * 7) % 45 for i in range(60)],
            "city": ["Kanpur", "Delhi", "Mumbai"] * 20,
            "score": [float(i) for i in range(60)],
            "churn": [0, 1] * 30,
        }
    )


def codes(report) -> set[str]:
    return {f.issue_code for f in report.findings}


# --- multiple checks, one report ----------------------------------------

def test_default_engine_registers_all_nine_checks():
    names = [d.name for d in default_diagnostics()]

    assert len(names) == 9
    assert len(set(names)) == 9


def test_engine_runs_all_dataset_checks_without_a_target():
    report = DatasetDiagnosticEngine().run(problem_dataset())

    assert DATA_ISSUE_CODES <= codes(report)
    assert "CLASS_IMBALANCE" not in codes(report)
    assert report.row_count == 200
    assert report.column_count == 7


def test_engine_with_target_adds_target_findings():
    report = DatasetDiagnosticEngine().run(problem_dataset(), target_column="default_status")

    assert DATA_ISSUE_CODES | {"CLASS_IMBALANCE"} <= codes(report)
    assert report.target_column == "default_status"
    assert report.target_task == "classification"
    imbalance = next(f for f in report.findings if f.issue_code == "CLASS_IMBALANCE")
    assert imbalance.evidence["majority_class"]["count"] == 188
    assert imbalance.evidence["minority_class"]["count"] == 12


def test_findings_carry_expected_evidence_from_the_real_checks():
    report = DatasetDiagnosticEngine().run(problem_dataset(), target_column="default_status")
    by_code = {f.issue_code: f for f in report.findings}

    assert by_code["DUPLICATE_ROWS"].evidence["duplicate_count"] == 8
    assert by_code["CONSTANT_COLUMN"].affected_columns == ["country"]
    assert by_code["NEAR_CONSTANT_COLUMN"].affected_columns == ["status"]
    assert by_code["HIGH_CARDINALITY"].affected_columns == ["branch"]
    assert by_code["POTENTIAL_ID_COLUMN"].affected_columns == ["applicant_id"]
    assert by_code["MISSING_VALUES"].affected_columns == ["income"]
    assert by_code["NUMERICAL_OUTLIERS"].affected_columns == ["income"]


def test_target_is_not_reported_by_feature_checks():
    report = DatasetDiagnosticEngine().run(problem_dataset(), target_column="default_status")

    for finding in report.findings:
        if finding.category is not Category.TARGET:
            assert "default_status" not in finding.affected_columns


# --- checks_run / checks_skipped ----------------------------------------

def test_target_checks_are_skipped_and_recorded_without_a_target():
    report = DatasetDiagnosticEngine().run(clean_dataset())

    assert report.checks_skipped == ["target_validity", "class_imbalance"]
    assert "target_validity" not in report.checks_run
    assert len(report.checks_run) == 7


def test_all_checks_run_with_a_target():
    report = DatasetDiagnosticEngine().run(clean_dataset(), target_column="churn")

    assert report.checks_skipped == []
    assert len(report.checks_run) == 9


# --- severity counts and ordering ---------------------------------------

def test_severity_counts_match_the_findings():
    report = DatasetDiagnosticEngine().run(problem_dataset(), target_column="default_status")
    counts = report.severity_counts

    manual = {s: sum(1 for f in report.findings if f.severity is s) for s in Severity}
    assert counts == manual
    assert sum(counts.values()) == report.total_findings == len(report.findings)
    assert report.total_findings >= 8
    assert report.highest_severity is max((f.severity for f in report.findings), key=lambda s: s.rank)


def test_findings_are_sorted_by_severity_then_code():
    report = DatasetDiagnosticEngine().run(problem_dataset(), target_column="default_status")

    keys = [(-f.severity.rank, f.issue_code) for f in report.findings]
    assert keys == sorted(keys)


def test_clean_dataset_has_no_findings():
    report = DatasetDiagnosticEngine().run(clean_dataset(), target_column="churn")

    assert report.findings == []
    assert report.total_findings == 0
    assert report.highest_severity is None
    assert report.severity_counts == {s: 0 for s in Severity}


# --- report metadata ----------------------------------------------------

def test_report_identifies_the_dataset():
    report = DatasetDiagnosticEngine().run(clean_dataset(), dataset_id="abc-123")

    assert report.dataset_id == "abc-123"
    assert isinstance(report, DiagnosticReport)
    assert report.target_column is None
    assert report.target_task is None


# --- target handling ----------------------------------------------------

def test_unknown_target_column_is_reported_as_a_finding_not_raised():
    report = DatasetDiagnosticEngine().run(clean_dataset(), target_column="nope")

    [finding] = [f for f in report.findings if f.issue_code == "TARGET_NOT_FOUND"]
    assert finding.severity is Severity.CRITICAL
    assert finding.evidence["available_columns"] == ["age", "city", "score", "churn"]
    assert report.target_task is None
    assert report.checks_skipped == []


def test_regression_target_gets_no_imbalance_finding():
    df = clean_dataset().assign(price=[1.5 + 0.37 * i for i in range(60)])

    report = DatasetDiagnosticEngine().run(df, target_column="price")

    assert report.target_task == "regression"
    assert "CLASS_IMBALANCE" not in codes(report)


# --- invalid datasets ---------------------------------------------------

def test_empty_dataset_cannot_be_diagnosed():
    with pytest.raises(DiagnosticInputError) as exc_info:
        DatasetDiagnosticEngine().run(pd.DataFrame(columns=["a", "b"]))

    assert exc_info.value.code == "DATASET_NOT_VALID"
    assert [e["code"] for e in exc_info.value.details["errors"]] == ["EMPTY_DATASET"]


def test_dataset_without_columns_cannot_be_diagnosed():
    with pytest.raises(DiagnosticInputError) as exc_info:
        DatasetDiagnosticEngine().run(pd.DataFrame())

    assert exc_info.value.details["errors"][0]["code"] == "NO_COLUMNS"


def test_blank_column_names_cannot_be_diagnosed():
    df = pd.DataFrame({"a": [1, 2], "Unnamed: 1": [3, 4]})

    with pytest.raises(DiagnosticInputError) as exc_info:
        DatasetDiagnosticEngine().run(df)

    assert exc_info.value.details["errors"][0]["code"] == "INVALID_COLUMN_NAME"


# --- configuration and extensibility ------------------------------------

def test_custom_config_flows_to_the_checks():
    df = clean_dataset()
    strict = dataclasses.replace(DiagnosticConfig(), id_min_non_null_rows=5, id_uniqueness_threshold=0.9)

    assert "POTENTIAL_ID_COLUMN" not in codes(DatasetDiagnosticEngine().run(df))
    # 'score' is float, so it is never an ID candidate even with a looser threshold.
    assert "POTENTIAL_ID_COLUMN" not in codes(DatasetDiagnosticEngine(config=strict).run(df))

    ids = df.assign(row_id=[f"R{i}" for i in range(60)])
    assert "POTENTIAL_ID_COLUMN" in codes(DatasetDiagnosticEngine(config=strict).run(ids))


def test_custom_diagnostics_can_be_registered():
    class MarkerDiagnostic(Diagnostic):
        name = "marker"

        def diagnose(self, df, context):
            return [
                DiagnosticFinding(
                    issue_code="MARKER",
                    category=Category.DATA_QUALITY,
                    severity=Severity.INFO,
                    title="Marker",
                    message="Custom check ran.",
                    evidence={"rows": context.row_count},
                )
            ]

    report = DatasetDiagnosticEngine(diagnostics=[MarkerDiagnostic()]).run(clean_dataset())

    assert report.checks_run == ["marker"]
    assert codes(report) == {"MARKER"}
    assert report.severity_counts[Severity.INFO] == 1


def test_duplicate_diagnostic_names_are_rejected():
    first = default_diagnostics()[0]

    with pytest.raises(ValueError):
        DatasetDiagnosticEngine(diagnostics=[first, first])


# --- determinism and immutability ---------------------------------------

def test_same_input_gives_identical_reports():
    df = problem_dataset()

    first = DatasetDiagnosticEngine().run(df, target_column="default_status")
    second = DatasetDiagnosticEngine().run(df, target_column="default_status")

    assert first == second


def test_engine_does_not_modify_the_dataframe():
    df = problem_dataset()
    before = df.copy(deep=True)

    DatasetDiagnosticEngine().run(df, target_column="default_status")

    assert df.equals(before)
    assert list(df.columns) == list(before.columns)


# --- build_context ------------------------------------------------------

def test_build_context_uses_the_validator_column_classification():
    context = build_context(clean_dataset(), target_column="churn")

    assert context.row_count == 60
    assert "city" in context.categorical_columns
    assert "age" in context.numeric_columns
    assert context.target_column == "churn"
    assert context.target_task == "classification"
    assert context.feature_columns == ["age", "city", "score"]


def test_build_context_without_target_has_no_task():
    context = build_context(clean_dataset())

    assert context.target_column is None
    assert context.target_task is None


def test_build_context_with_unknown_target_does_not_raise():
    context = build_context(clean_dataset(), target_column="nope")

    assert context.target_column == "nope"
    assert context.target_task is None


# --- integration with the M4 loader -------------------------------------

def test_engine_works_on_a_dataset_loaded_by_m4_and_leaves_the_file_untouched(tmp_path):
    path = tmp_path / "dataset.csv"
    problem_dataset().to_csv(path, index=False)
    digest_before = hashlib.sha256(path.read_bytes()).hexdigest()

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df, target_column="default_status", dataset_id="ds-1")

    assert DATA_ISSUE_CODES | {"CLASS_IMBALANCE"} <= codes(report)
    assert report.dataset_id == "ds-1"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest_before