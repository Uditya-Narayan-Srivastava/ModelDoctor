import pytest

from app.ml.dataset.diagnostics.findings import (
    Category,
    DiagnosticFinding,
    DiagnosticReport,
    Severity,
)


def make_finding(
    severity: Severity | str = Severity.MEDIUM,
    issue_code: str = "MISSING_VALUES",
    category: Category | str = Category.DATA_QUALITY,
) -> DiagnosticFinding:
    return DiagnosticFinding(
        issue_code=issue_code,
        category=category,
        severity=severity,
        title="Missing values detected",
        message="Potential missing-value issue detected.",
        affected_columns=["income"],
        evidence={"missing_count": 127, "missing_percentage": 10.58},
    )


# --- Severity ---------------------------------------------------------

def test_severity_levels_are_exactly_the_five_expected():
    assert [s.value for s in Severity] == ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


def test_severity_rank_is_strictly_increasing():
    ranks = [s.rank for s in Severity]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == 5
    assert Severity.CRITICAL.rank > Severity.HIGH.rank > Severity.INFO.rank


def test_severity_serialises_as_plain_string():
    assert Severity.HIGH == "HIGH"


# --- DiagnosticFinding ------------------------------------------------

def test_finding_stores_all_fields():
    finding = make_finding()

    assert finding.issue_code == "MISSING_VALUES"
    assert finding.category is Category.DATA_QUALITY
    assert finding.severity is Severity.MEDIUM
    assert finding.title == "Missing values detected"
    assert finding.message == "Potential missing-value issue detected."
    assert finding.affected_columns == ["income"]
    assert finding.evidence["missing_count"] == 127


def test_finding_accepts_severity_and_category_as_strings():
    finding = make_finding(severity="HIGH", category="TARGET")

    assert finding.severity is Severity.HIGH
    assert finding.category is Category.TARGET


def test_finding_rejects_invalid_severity():
    with pytest.raises(ValueError):
        make_finding(severity="SEVERE")


def test_finding_rejects_invalid_category():
    with pytest.raises(ValueError):
        make_finding(category="NOT_A_CATEGORY")


def test_finding_rejects_empty_issue_code():
    with pytest.raises(ValueError):
        make_finding(issue_code="   ")


def test_finding_defaults_to_no_columns_and_no_evidence():
    finding = DiagnosticFinding(
        issue_code="DUPLICATE_ROWS",
        category=Category.DATA_QUALITY,
        severity=Severity.LOW,
        title="t",
        message="m",
    )

    assert finding.affected_columns == []
    assert finding.evidence == {}


def test_finding_copies_affected_columns_list():
    columns = ["a", "b"]
    finding = DiagnosticFinding(
        issue_code="X",
        category=Category.DATA_QUALITY,
        severity=Severity.LOW,
        title="t",
        message="m",
        affected_columns=columns,
    )
    columns.append("c")

    assert finding.affected_columns == ["a", "b"]


# --- DiagnosticReport -------------------------------------------------

def test_empty_report_has_zero_counts_and_no_highest_severity():
    report = DiagnosticReport(row_count=100, column_count=5)

    assert report.total_findings == 0
    assert report.highest_severity is None
    assert report.severity_counts == {s: 0 for s in Severity}
    assert len(report.severity_counts) == 5


def test_report_identifies_the_dataset():
    report = DiagnosticReport(
        row_count=1000, column_count=14, dataset_id="abc-123", target_column="default_status"
    )

    assert report.dataset_id == "abc-123"
    assert report.row_count == 1000
    assert report.column_count == 14
    assert report.target_column == "default_status"


def test_report_dataset_id_and_target_are_optional():
    report = DiagnosticReport(row_count=1, column_count=1)

    assert report.dataset_id is None
    assert report.target_column is None


def test_report_counts_each_severity():
    report = DiagnosticReport(
        row_count=100,
        column_count=5,
        findings=[
            make_finding(Severity.CRITICAL),
            make_finding(Severity.HIGH),
            make_finding(Severity.HIGH),
            make_finding(Severity.MEDIUM),
            make_finding(Severity.LOW),
            make_finding(Severity.LOW),
            make_finding(Severity.LOW),
            make_finding(Severity.INFO),
        ],
    )
    counts = report.severity_counts

    assert report.total_findings == 8
    assert counts[Severity.CRITICAL] == 1
    assert counts[Severity.HIGH] == 2
    assert counts[Severity.MEDIUM] == 1
    assert counts[Severity.LOW] == 3
    assert counts[Severity.INFO] == 1
    assert sum(counts.values()) == report.total_findings


def test_report_highest_severity():
    report = DiagnosticReport(
        row_count=10,
        column_count=2,
        findings=[make_finding(Severity.LOW), make_finding(Severity.HIGH), make_finding(Severity.INFO)],
    )

    assert report.highest_severity is Severity.HIGH


def test_report_counts_update_automatically_when_findings_change():
    report = DiagnosticReport(row_count=10, column_count=2)
    assert report.total_findings == 0

    report.findings.append(make_finding(Severity.CRITICAL))

    assert report.total_findings == 1
    assert report.severity_counts[Severity.CRITICAL] == 1
    assert report.highest_severity is Severity.CRITICAL


def test_reports_do_not_share_default_findings_list():
    first = DiagnosticReport(row_count=1, column_count=1)
    second = DiagnosticReport(row_count=1, column_count=1)
    first.findings.append(make_finding())

    assert second.findings == []