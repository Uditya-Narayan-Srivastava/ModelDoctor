from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml.dataset.diagnostics.findings import Category, DiagnosticReport, Severity


class DiagnosticRequest(BaseModel):
    target_column: str | None = Field(
        default=None,
        description=(
            "Optional name of the target (label) column. When omitted, the "
            "target-related checks are skipped and listed in `checks_skipped`."
        ),
        examples=["default_status"],
    )

    @field_validator("target_column")
    @classmethod
    def reject_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("target_column must not be blank")
        return value


class DiagnosticFindingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    issue_code: str
    category: Category
    severity: Severity
    title: str
    message: str
    affected_columns: list[str]
    evidence: dict[str, Any]


class SeverityCountsResponse(BaseModel):
    critical: int
    high: int
    medium: int
    low: int
    info: int


class DiagnosticReportResponse(BaseModel):
    dataset_id: uuid.UUID
    row_count: int
    column_count: int
    target_column: str | None
    target_task: str | None
    total_findings: int
    highest_severity: Severity | None
    severity_counts: SeverityCountsResponse
    checks_run: list[str]
    checks_skipped: list[str]
    findings: list[DiagnosticFindingResponse]

    @classmethod
    def from_report(cls, report: DiagnosticReport) -> "DiagnosticReportResponse":
        counts = report.severity_counts
        return cls(
            dataset_id=report.dataset_id,
            row_count=report.row_count,
            column_count=report.column_count,
            target_column=report.target_column,
            target_task=report.target_task,
            total_findings=report.total_findings,
            highest_severity=report.highest_severity,
            severity_counts=SeverityCountsResponse(
                critical=counts[Severity.CRITICAL],
                high=counts[Severity.HIGH],
                medium=counts[Severity.MEDIUM],
                low=counts[Severity.LOW],
                info=counts[Severity.INFO],
            ),
            checks_run=report.checks_run,
            checks_skipped=report.checks_skipped,
            findings=[DiagnosticFindingResponse.model_validate(f) for f in report.findings],
        )