import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity
from app.ml.dataset.diagnostics.id_columns import IdColumnDiagnostic

N = 50


def run(df, context):
    return IdColumnDiagnostic().diagnose(df, context)


def codes(prefix: str = "APP-", n: int = N) -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(n)]


def shuffled_ints(n: int = N) -> list[int]:
    return [(i * 7919) % 10007 for i in range(n)]  # unique, not consecutive


# --- strong evidence ---------------------------------------------------

def test_strong_unique_text_column_with_id_name(make_context):
    df = pd.DataFrame({"applicant_id": codes(), "age": [20 + i % 40 for i in range(N)]})

    [finding] = run(df, make_context(df))

    assert finding.issue_code == "POTENTIAL_ID_COLUMN"
    assert finding.affected_columns == ["applicant_id"]
    info = finding.evidence["per_column"]["applicant_id"]
    assert info["evidence_strength"] == "strong"
    assert info["unique_count"] == N
    assert info["uniqueness_ratio"] == 1.0
    assert info["name_matches_id_pattern"] is True
    assert info["is_consecutive_integer"] is False
    assert any("identifier token" in reason for reason in info["reasons"])
    assert finding.severity is Severity.MEDIUM
    assert finding.evidence["columns_by_strength"] == {"strong": ["applicant_id"], "weak": []}


def test_strong_consecutive_integers_without_id_name(make_context):
    df = pd.DataFrame({"row_number": list(range(1, N + 1)), "age": [20 + i % 40 for i in range(N)]})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["row_number"]
    assert info["evidence_strength"] == "strong"
    assert info["is_consecutive_integer"] is True
    assert info["name_matches_id_pattern"] is False
    assert finding.severity is Severity.MEDIUM


def test_strong_unique_integers_with_id_name_not_consecutive(make_context):
    df = pd.DataFrame({"customer_id": shuffled_ints()})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["customer_id"]
    assert info["evidence_strength"] == "strong"
    assert info["is_consecutive_integer"] is False


@pytest.mark.parametrize("name", ["customerId", "ID", "user-id", "uuid", "Applicant ID"])
def test_id_name_variants_are_recognised(make_context, name):
    df = pd.DataFrame({name: codes()})

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"][name]["name_matches_id_pattern"] is True


# --- weak evidence -----------------------------------------------------

def test_weak_unique_text_column_without_id_name(make_context):
    df = pd.DataFrame({"comment": [f"free text number {i}" for i in range(N)]})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["comment"]
    assert info["evidence_strength"] == "weak"
    assert info["name_matches_id_pattern"] is False
    assert finding.severity is Severity.LOW
    assert finding.evidence["columns_by_strength"] == {"strong": [], "weak": ["comment"]}
    assert any("free text" in reason for reason in info["reasons"])


def test_words_that_merely_contain_id_are_not_name_evidence(make_context):
    df = pd.DataFrame({"paid": codes(), "valid": codes("V-")})

    [finding] = run(df, make_context(df))

    assert finding.evidence["per_column"]["paid"]["name_matches_id_pattern"] is False
    assert finding.evidence["per_column"]["valid"]["evidence_strength"] == "weak"


def test_mixed_strong_and_weak_uses_strong_severity(make_context):
    df = pd.DataFrame({"comment": [f"text {i}" for i in range(N)], "user_id": codes()})

    [finding] = run(df, make_context(df))

    assert finding.affected_columns == ["comment", "user_id"]
    assert finding.severity is Severity.MEDIUM


# --- absent evidence ---------------------------------------------------

def test_id_name_alone_is_not_enough(make_context):
    df = pd.DataFrame({"customer_id": [i % 5 for i in range(100)]})  # 5 distinct ids

    assert run(df, make_context(df)) == []


def test_id_named_text_column_with_repeats_is_not_flagged(make_context):
    df = pd.DataFrame({"user_id": [f"u{i % 10}" for i in range(100)]})

    assert run(df, make_context(df)) == []


def test_unique_integer_measurement_without_id_signals_is_not_flagged(make_context):
    df = pd.DataFrame({"income": [30000 + i * 1013 for i in range(N)]})

    assert run(df, make_context(df)) == []


def test_float_columns_are_not_candidates(make_context):
    df = pd.DataFrame({"score": [i * 0.37 for i in range(N)], "customer_id": [float(i) for i in range(N)]})

    assert run(df, make_context(df)) == []


def test_ratio_just_below_threshold_is_not_flagged(make_context):
    values = codes(n=47) + ["APP-0000", "APP-0001", "APP-0002"]  # 47 unique of 50 = 0.94
    df = pd.DataFrame({"applicant_id": values})

    assert run(df, make_context(df)) == []


def test_ratio_at_threshold_is_flagged(make_context):
    values = codes(n=19) + ["APP-0000"]  # 19 unique of 20 = 0.95
    df = pd.DataFrame({"applicant_id": values})

    assert len(run(df, make_context(df))) == 1


def test_low_cardinality_categorical_is_not_flagged(make_context):
    df = pd.DataFrame({"city": ["Kanpur", "Delhi", "Mumbai"] * 20})

    assert run(df, make_context(df)) == []


# --- small datasets, missing values, target ---------------------------

def test_small_dataset_is_not_flagged_even_with_id_name(make_context):
    df = pd.DataFrame({"id": codes(n=10)})

    assert run(df, make_context(df)) == []


def test_small_dataset_flagged_when_minimum_rows_lowered(make_context):
    config = dataclasses.replace(DiagnosticConfig(), id_min_non_null_rows=5)
    df = pd.DataFrame({"id": codes(n=10)})

    assert len(run(df, make_context(df, config=config))) == 1


def test_missing_values_are_excluded_from_uniqueness(make_context):
    df = pd.DataFrame({"applicant_id": codes(n=40) + [np.nan] * 10})

    [finding] = run(df, make_context(df))

    info = finding.evidence["per_column"]["applicant_id"]
    assert info["non_null_count"] == 40
    assert info["missing_count"] == 10
    assert info["uniqueness_ratio"] == 1.0


def test_target_column_is_excluded(make_context):
    df = pd.DataFrame({"label_id": codes(), "age": [20 + i % 40 for i in range(N)]})

    assert run(df, make_context(df, target_column="label_id")) == []


def test_empty_dataset_returns_no_findings(make_context):
    df = pd.DataFrame(columns=["id", "b"])

    assert run(df, make_context(df)) == []
    assert run(pd.DataFrame(), make_context(pd.DataFrame())) == []


# --- config, structure, immutability -----------------------------------

def test_severity_follows_overridden_config(make_context):
    config = dataclasses.replace(DiagnosticConfig(), potential_id_strong_severity="HIGH")
    df = pd.DataFrame({"applicant_id": codes()})

    [finding] = run(df, make_context(df, config=config))

    assert finding.severity is Severity.HIGH


def test_config_rejects_invalid_id_min_rows():
    with pytest.raises(ValueError):
        DiagnosticConfig(id_min_non_null_rows=1)


def test_config_defaults_for_id_settings():
    config = DiagnosticConfig()

    assert config.id_min_non_null_rows == 20
    assert config.potential_id_strong_severity is Severity.MEDIUM
    assert config.potential_id_weak_severity is Severity.LOW


def test_finding_follows_m51_structure(make_context):
    df = pd.DataFrame({"applicant_id": codes()})

    [finding] = run(df, make_context(df))

    assert isinstance(finding, DiagnosticFinding)
    assert isinstance(finding.severity, Severity)
    assert finding.category is Category.COLUMN_STRUCTURE
    assert "Potential" in finding.message
    json.dumps(finding.evidence)
    assert type(finding.evidence["per_column"]["applicant_id"]["unique_count"]) is int


def test_diagnostic_does_not_modify_dataframe(make_context):
    df = pd.DataFrame({"applicant_id": codes(), "n": list(range(N))})
    before = df.copy(deep=True)

    run(df, make_context(df))

    assert df.equals(before)