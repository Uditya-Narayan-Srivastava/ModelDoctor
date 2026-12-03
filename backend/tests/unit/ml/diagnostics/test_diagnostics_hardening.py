"""
M5.6 hardening and integration tests for the dataset diagnostic engine.

These run the real M4 loader and validator plus the real engine on
awkward inputs and check three things: nothing crashes, the report is
strictly JSON-compliant (the API serialises with allow_nan=False), and
the evidence matches an independent recomputation with plain pandas.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.engine import DatasetDiagnosticEngine
from app.ml.dataset.diagnostics.findings import Category, Severity
from app.ml.dataset.exceptions import DiagnosticInputError
from app.ml.dataset.loader import DatasetLoader
from app.ml.dataset.validator import DatasetValidator

ROWS = 60


def _target() -> list[int]:
    return [i % 2 for i in range(ROWS)]


# --- dataset builders (each includes a 0/1 column named "target") --------

def build_realistic() -> pd.DataFrame:
    rows = []
    for i in range(400):
        income = 30000.0 + ((i * 37) % 40) * 1000
        if i in (50, 150, 250):
            income = 800000.0
        elif i % 13 == 5:
            income = np.nan
        rows.append(
            {
                "customer_id": f"C-{i:05d}",
                "age": 20 + (i * 7) % 45,
                "income": income,
                "country": "India",
                "tier": "gold" if i % 50 == 0 else "basic",
                "branch": f"B{i % 70:02d}",
                "target": 1 if i % 12 == 0 else 0,
            }
        )
    rows += rows[:20]
    return pd.DataFrame(rows)


def build_all_missing_column() -> pd.DataFrame:
    return pd.DataFrame({"x": [float(i) for i in range(ROWS)], "empty": np.nan, "target": _target()})


def build_mixed_type_text() -> pd.DataFrame:
    return pd.DataFrame({"mixed": ["1", "2", "N/A", "x"] * 15, "target": _target()})


def build_boolean_column() -> pd.DataFrame:
    return pd.DataFrame({"flag": [True, False] * 30, "target": _target()})


def build_date_column() -> pd.DataFrame:
    return pd.DataFrame(
        {"when": pd.date_range("2024-01-01", periods=ROWS).astype(str), "target": _target()}
    )


def build_unicode_names() -> pd.DataFrame:
    return pd.DataFrame(
        {"आय (income)": [float(i) for i in range(ROWS)], "naïve y": _target(), "target": _target()}
    )


def build_one_row() -> pd.DataFrame:
    return pd.DataFrame({"x": [1.0], "target": [1]})


def build_two_rows() -> pd.DataFrame:
    return pd.DataFrame({"x": [1.0, 2.0], "target": [0, 1]})


def build_wide() -> pd.DataFrame:
    data = {f"c{i}": ["a"] * (ROWS - 1) + ["b"] for i in range(150)}
    data["target"] = _target()
    return pd.DataFrame(data)


def build_huge_integers() -> pd.DataFrame:
    return pd.DataFrame({"big": [2**62 + i for i in range(ROWS)], "target": _target()})


def build_tiny_floats() -> pd.DataFrame:
    return pd.DataFrame({"tiny": [1e-300 * i for i in range(ROWS)], "target": _target()})


def build_infinite_values() -> pd.DataFrame:
    values = [float(i) for i in range(ROWS - 2)] + [np.inf, -np.inf]
    return pd.DataFrame({"x": values, "target": _target()})


def build_everything_constant() -> pd.DataFrame:
    return pd.DataFrame({"a": [1] * ROWS, "b": ["x"] * ROWS, "target": [0] * ROWS})


def build_all_duplicates() -> pd.DataFrame:
    return pd.DataFrame({"a": [1] * ROWS, "target": [0] * ROWS})


def build_float_limit_overflow() -> pd.DataFrame:
    # Q1 near 0 and Q3 near 1e308: the IQR upper bound overflows to inf
    # while a genuine outlier exists on the other side.
    values = [-1.7e308] + [float(i) for i in range(1, 30)] + [1e308 - i * 1e300 for i in range(30)]
    return pd.DataFrame({"x": values, "target": _target()})


BUILDERS = {
    "realistic": build_realistic,
    "all_missing_column": build_all_missing_column,
    "mixed_type_text": build_mixed_type_text,
    "boolean_column": build_boolean_column,
    "date_column": build_date_column,
    "unicode_names": build_unicode_names,
    "one_row": build_one_row,
    "two_rows": build_two_rows,
    "wide": build_wide,
    "huge_integers": build_huge_integers,
    "tiny_floats": build_tiny_floats,
    "infinite_values": build_infinite_values,
    "everything_constant": build_everything_constant,
    "all_duplicates": build_all_duplicates,
    "float_limit_overflow": build_float_limit_overflow,
}


def _roundtrip(df: pd.DataFrame, tmp_path) -> pd.DataFrame:
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return DatasetLoader().load(str(path))


# --- robustness battery --------------------------------------------------

@pytest.mark.parametrize("name", list(BUILDERS))
def test_engine_handles_awkward_datasets_and_emits_strict_json(name, tmp_path):
    df = _roundtrip(BUILDERS[name](), tmp_path)

    for target in (None, "target"):
        report = DatasetDiagnosticEngine().run(df, target_column=target)

        assert report.row_count == len(df)
        assert report.column_count == df.shape[1]
        assert sum(report.severity_counts.values()) == report.total_findings
        for finding in report.findings:
            assert isinstance(finding.severity, Severity)
            assert isinstance(finding.category, Category)
            assert finding.issue_code and finding.title and finding.message
            assert all(isinstance(c, str) for c in finding.affected_columns)
            # The API serialises with allow_nan=False: NaN/inf would be a 500.
            json.dumps(finding.evidence, allow_nan=False)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_engine_is_deterministic_and_never_mutates_input(name, tmp_path):
    df = _roundtrip(BUILDERS[name](), tmp_path)
    before = df.copy(deep=True)

    first = DatasetDiagnosticEngine().run(df, target_column="target")
    second = DatasetDiagnosticEngine().run(df, target_column="target")

    assert first == second
    assert df.equals(before)


# --- hardening fix: non-finite IQR statistics ----------------------------

def test_overflowing_iqr_bounds_are_skipped_instead_of_emitting_infinity():
    df = build_float_limit_overflow()
    df["good"] = [float(v) for v in range(1, ROWS)] + [1000.0]

    report = DatasetDiagnosticEngine().run(df)

    outliers = next(f for f in report.findings if f.issue_code == "NUMERICAL_OUTLIERS")
    assert outliers.affected_columns == ["good"]
    assert outliers.evidence["skipped_columns"]["x"] == "NON_FINITE_STATISTICS"
    json.dumps(outliers.evidence, allow_nan=False)


def test_infinite_cell_values_do_not_break_outlier_evidence(tmp_path):
    df = _roundtrip(build_infinite_values(), tmp_path)

    report = DatasetDiagnosticEngine().run(df)

    for finding in report.findings:
        json.dumps(finding.evidence, allow_nan=False)


# --- evidence checked against an independent pandas recomputation --------

def test_evidence_matches_independent_recomputation(tmp_path):
    df = _roundtrip(build_realistic(), tmp_path)
    report = DatasetDiagnosticEngine().run(df, target_column="target")
    by_code = {f.issue_code: f for f in report.findings}
    features = [c for c in df.columns if c != "target"]

    # missing values
    missing = by_code["MISSING_VALUES"].evidence["per_column"]
    expected_missing = {c: int(df[c].isna().sum()) for c in features if df[c].isna().any()}
    assert {c: v["missing_count"] for c, v in missing.items()} == expected_missing
    assert by_code["MISSING_VALUES"].evidence["total_missing_cells"] == sum(expected_missing.values())

    # duplicates
    duplicates = by_code["DUPLICATE_ROWS"].evidence
    assert duplicates["duplicate_count"] == int(df.duplicated().sum())
    assert duplicates["unique_row_count"] == len(df.drop_duplicates())
    assert duplicates["rows_involved_in_duplicates"] == int(df.duplicated(keep=False).sum())

    # constant / near-constant
    assert by_code["CONSTANT_COLUMN"].affected_columns == ["country"]
    tier = by_code["NEAR_CONSTANT_COLUMN"].evidence["per_column"]["tier"]
    counts = df["tier"].value_counts()
    assert tier["dominant_value"] == counts.index[0]
    assert tier["dominant_count"] == int(counts.iloc[0])
    assert tier["proportion"] == round(counts.iloc[0] / df["tier"].count(), 4)

    # high cardinality and ID
    branch = by_code["HIGH_CARDINALITY"].evidence["per_column"]["branch"]
    assert branch["unique_count"] == df["branch"].nunique()
    ident = by_code["POTENTIAL_ID_COLUMN"].evidence["per_column"]["customer_id"]
    assert ident["unique_count"] == df["customer_id"].nunique()
    assert ident["uniqueness_ratio"] == round(df["customer_id"].nunique() / len(df), 4)

    # outliers: recompute IQR with numpy
    income = df["income"].dropna().to_numpy()
    q1, q3 = np.percentile(income, [25, 75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    expected_outliers = int(((income < lower) | (income > upper)).sum())
    stats = by_code["NUMERICAL_OUTLIERS"].evidence["per_column"]["income"]
    assert stats["outlier_count"] == expected_outliers
    assert stats["q1"] == round(float(q1), 4)
    assert stats["upper_bound"] == round(float(upper), 4)

    # class imbalance
    classes = df["target"].value_counts()
    imbalance = by_code["CLASS_IMBALANCE"].evidence
    assert imbalance["majority_class"]["count"] == int(classes.max())
    assert imbalance["minority_class"]["count"] == int(classes.min())
    assert imbalance["imbalance_ratio"] == round(classes.max() / classes.min(), 2)


def test_engine_agrees_with_the_m4_validator(tmp_path):
    df = _roundtrip(build_realistic(), tmp_path)
    metadata = DatasetValidator().validate(df).metadata

    report = DatasetDiagnosticEngine().run(df)  # no target: every column is a feature
    by_code = {f.issue_code: f for f in report.findings}

    assert report.row_count == metadata.row_count
    assert report.column_count == metadata.column_count
    assert by_code["DUPLICATE_ROWS"].evidence["duplicate_count"] == metadata.duplicate_row_count
    assert ("MISSING_VALUES" in by_code) == metadata.has_missing_values
    assert "customer_id" in metadata.categorical_columns
    assert set(by_code["NUMERICAL_OUTLIERS"].affected_columns) <= set(metadata.numeric_columns)


# --- real-file inputs through the M4 loader ------------------------------

def _write(tmp_path, content: str | bytes, name: str = "data.csv"):
    path = tmp_path / name
    path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
    return path


def _rows(n: int = 30) -> str:
    return "\n".join(f"{20 + i},{1000 + i * 7}" for i in range(n))


def test_utf8_bom_header_is_read_cleanly(tmp_path):
    path = _write(tmp_path, "\ufeffage,income\n" + _rows() + "\n")

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df, target_column="age")

    assert list(df.columns) == ["age", "income"]
    assert "TARGET_NOT_FOUND" not in {f.issue_code for f in report.findings}


def test_latin1_encoded_file_is_diagnosed(tmp_path):
    text = "name,city\n" + "\n".join(f"caf\xe9{i},Z\xfcrich" for i in range(30)) + "\n"
    path = _write(tmp_path, text.encode("latin-1"))

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df)

    assert report.row_count == 30
    for finding in report.findings:
        json.dumps(finding.evidence, allow_nan=False)


def test_crlf_line_endings_are_handled(tmp_path):
    path = _write(tmp_path, "age,income\r\n" + _rows().replace("\n", "\r\n") + "\r\n")

    df = DatasetLoader().load(str(path))

    assert df.shape == (30, 2)
    DatasetDiagnosticEngine().run(df)


def test_quoted_fields_with_commas_are_handled(tmp_path):
    body = "\n".join(f'"Doe, John {i}",{i % 3}' for i in range(40))
    path = _write(tmp_path, "name,group\n" + body + "\n")

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df)

    assert df.shape == (40, 2)
    assert df["name"].iloc[0] == "Doe, John 0"
    assert report.column_count == 2


def test_index_style_blank_header_is_rejected_by_m4_validation(tmp_path):
    path = _write(tmp_path, ",age,income\n" + "\n".join(f"{i},{20 + i},{1000 + i}" for i in range(30)) + "\n")

    df = DatasetLoader().load(str(path))
    with pytest.raises(DiagnosticInputError) as exc_info:
        DatasetDiagnosticEngine().run(df)

    assert exc_info.value.details["errors"][0]["code"] == "INVALID_COLUMN_NAME"


def test_semicolon_delimited_file_is_read_as_one_column(tmp_path):
    # Documented limitation: only comma-separated files are supported.
    path = _write(tmp_path, "a;b;target\n" + "\n".join(f"{i};{i * 2};{i % 2}" for i in range(30)) + "\n")

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df)

    assert df.shape[1] == 1
    assert report.column_count == 1


def test_header_with_padding_does_not_match_a_trimmed_target_name(tmp_path):
    path = _write(tmp_path, " age,income\n" + _rows() + "\n")

    df = DatasetLoader().load(str(path))
    report = DatasetDiagnosticEngine().run(df, target_column="age")

    assert list(df.columns) == [" age", "income"]
    assert "TARGET_NOT_FOUND" in {f.issue_code for f in report.findings}


def test_diagnosing_a_file_never_changes_it(tmp_path):
    path = _write(tmp_path, "\ufeffage,income\n" + _rows() + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    DatasetDiagnosticEngine().run(DatasetLoader().load(str(path)), target_column="age")

    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


# --- dataset kinds -------------------------------------------------------

def test_date_like_text_column_is_not_reported_as_high_cardinality_or_id(tmp_path):
    n = 200
    df = pd.DataFrame(
        {
            "when": pd.date_range("2023-01-01", periods=n).astype(str),
            "x": [float(i % 7) for i in range(n)],
            "target": [i % 2 for i in range(n)],
        }
    )

    report = DatasetDiagnosticEngine().run(_roundtrip(df, tmp_path), target_column="target")

    flagged = {c for f in report.findings for c in f.affected_columns}
    assert "when" not in flagged


def test_large_dataset_completes_with_strict_json_output(tmp_path):
    n = 50_000
    df = pd.DataFrame(
        {
            "id": [f"ID-{i:07d}" for i in range(n)],
            "age": [18 + (i * 7) % 60 for i in range(n)],
            "income": [30000.0 + ((i * 37) % 4000) for i in range(n)],
            "city": [f"city{i % 300}" for i in range(n)],
            "target": [1 if i % 14 == 0 else 0 for i in range(n)],
        }
    )

    report = DatasetDiagnosticEngine().run(_roundtrip(df, tmp_path), target_column="target")

    codes = {f.issue_code for f in report.findings}
    assert {"POTENTIAL_ID_COLUMN", "HIGH_CARDINALITY", "CLASS_IMBALANCE"} <= codes
    for finding in report.findings:
        json.dumps(finding.evidence, allow_nan=False)


def test_wide_dataset_messages_stay_short_and_evidence_is_complete(tmp_path):
    report = DatasetDiagnosticEngine().run(_roundtrip(build_wide(), tmp_path))

    near_constant = next(f for f in report.findings if f.issue_code == "NEAR_CONSTANT_COLUMN")
    assert len(near_constant.affected_columns) == 150
    assert len(near_constant.evidence["per_column"]) == 150
    assert "and 145 more" in near_constant.message
    assert len(near_constant.message) < 400


def test_dataset_with_no_issues_gives_an_empty_clean_report(tmp_path):
    df = pd.DataFrame(
        {
            "age": [20 + (i * 7) % 45 for i in range(60)],
            "city": ["Kanpur", "Delhi", "Mumbai"] * 20,
            "score": [float(i) for i in range(60)],
            "churn": [0, 1] * 30,
        }
    )

    report = DatasetDiagnosticEngine().run(_roundtrip(df, tmp_path), target_column="churn")

    assert report.findings == []
    assert report.highest_severity is None
    assert report.severity_counts == {s: 0 for s in Severity}
    assert len(report.checks_run) == 9


# --- target scenarios through the engine ---------------------------------

def test_single_class_target_is_critical_and_has_no_imbalance_finding(tmp_path):
    report = DatasetDiagnosticEngine().run(
        _roundtrip(build_everything_constant(), tmp_path), target_column="target"
    )
    codes = {f.issue_code for f in report.findings}

    assert "TARGET_SINGLE_CLASS" in codes
    assert "CLASS_IMBALANCE" not in codes
    assert report.highest_severity is Severity.CRITICAL


def test_entirely_missing_target_is_reported_once(tmp_path):
    df = pd.DataFrame({"x": [float(i) for i in range(ROWS)], "target": np.nan})

    report = DatasetDiagnosticEngine().run(_roundtrip(df, tmp_path), target_column="target")
    target_findings = [f for f in report.findings if f.category is Category.TARGET]

    assert [f.issue_code for f in target_findings] == ["TARGET_MISSING"]
    assert target_findings[0].severity is Severity.CRITICAL


def test_regression_target_never_gets_classification_checks(tmp_path):
    df = pd.DataFrame(
        {"x": [float(i) for i in range(ROWS)], "price": [1.5 + 0.37 * i for i in range(ROWS)]}
    )

    report = DatasetDiagnosticEngine().run(_roundtrip(df, tmp_path), target_column="price")

    assert report.target_task == "regression"
    assert not {"CLASS_IMBALANCE", "TARGET_SINGLE_CLASS"} & {f.issue_code for f in report.findings}


def test_custom_thresholds_change_what_is_reported(tmp_path):
    df = _roundtrip(build_realistic(), tmp_path)
    default = DatasetDiagnosticEngine().run(df, target_column="target")
    strict_config = DiagnosticConfig(outlier_iqr_multiplier=50.0)
    strict = DatasetDiagnosticEngine(config=strict_config).run(df, target_column="target")

    assert "NUMERICAL_OUTLIERS" in {f.issue_code for f in default.findings}
    assert "NUMERICAL_OUTLIERS" not in {f.issue_code for f in strict.findings}