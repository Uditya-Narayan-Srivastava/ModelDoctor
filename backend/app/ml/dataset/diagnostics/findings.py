from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """
    Heuristic severity levels. These are NOT universal ML truths: the
    thresholds that map evidence to a severity live in DiagnosticConfig.
    """

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        """0 (INFO) .. 4 (CRITICAL); use for sorting and comparisons."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class Category(str, Enum):
    DATA_QUALITY = "DATA_QUALITY"
    COLUMN_STRUCTURE = "COLUMN_STRUCTURE"
    TARGET = "TARGET"


@dataclass
class DiagnosticFinding:
    """
    One evidence-backed observation about a dataset.

    It must answer: WHAT was detected (issue_code, title, message),
    WHERE (affected_columns), and HOW MUCH / WHY (evidence).

    `severity` and `category` accept either the enum member or its
    string value ("HIGH"); anything else raises ValueError, so an
    invalid severity can never enter a report.
    """

    issue_code: str
    category: Category
    severity: Severity
    title: str
    message: str
    affected_columns: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.issue_code or not self.issue_code.strip():
            raise ValueError("issue_code must not be empty.")
        self.category = Category(self.category)
        self.severity = Severity(self.severity)
        self.affected_columns = list(self.affected_columns)


@dataclass
class DiagnosticReport:
    """
    The complete output of a dataset diagnosis.

    Severity counts are properties computed from `findings` on every
    access, so they can never be out of sync with the findings list.
    `checks_run` / `checks_skipped` record which diagnostics executed,
    so an empty findings list can be told apart from "not checked";
    `target_task` is the inferred classification/regression task.
    """

    row_count: int
    column_count: int
    dataset_id: str | None = None
    target_column: str | None = None
    findings: list[DiagnosticFinding] = field(default_factory=list)
    target_task: str | None = None
    checks_run: list[str] = field(default_factory=list)
    checks_skipped: list[str] = field(default_factory=list)

    @property
    def total_findings(self) -> int:
        return len(self.findings)

    @property
    def severity_counts(self) -> dict[Severity, int]:
        """Count per severity; every level is present, even when 0."""
        counts = {severity: 0 for severity in Severity}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts

    @property
    def highest_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)