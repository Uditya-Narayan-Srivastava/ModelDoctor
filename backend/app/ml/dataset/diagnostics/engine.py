import logging

import pandas as pd

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.cardinality import CardinalityDiagnostic
from app.ml.dataset.diagnostics.class_imbalance import ClassImbalanceDiagnostic
from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.constant_columns import ConstantColumnDiagnostic
from app.ml.dataset.diagnostics.context_builder import build_context
from app.ml.dataset.diagnostics.duplicates import DuplicateDiagnostic
from app.ml.dataset.diagnostics.findings import DiagnosticFinding, DiagnosticReport
from app.ml.dataset.diagnostics.id_columns import IdColumnDiagnostic
from app.ml.dataset.diagnostics.missing_values import MissingValueDiagnostic
from app.ml.dataset.diagnostics.near_constant import NearConstantColumnDiagnostic
from app.ml.dataset.diagnostics.outliers import OutlierDiagnostic
from app.ml.dataset.diagnostics.target import TargetDiagnostic

logger = logging.getLogger(__name__)


def default_diagnostics() -> list[Diagnostic]:
    """The standard checks, in a fixed order. Register new checks here."""
    return [
        MissingValueDiagnostic(),
        DuplicateDiagnostic(),
        ConstantColumnDiagnostic(),
        NearConstantColumnDiagnostic(),
        CardinalityDiagnostic(),
        IdColumnDiagnostic(),
        OutlierDiagnostic(),
        TargetDiagnostic(),
        ClassImbalanceDiagnostic(),
    ]


class DatasetDiagnosticEngine:
    """
    Runs every registered diagnostic against a DataFrame and assembles
    one DiagnosticReport.

    Independent of FastAPI and the database; usable directly:

        report = DatasetDiagnosticEngine().run(df, target_column="churn")

    Diagnosis only: the DataFrame is never modified and the result is
    deterministic for a given dataset and configuration. Diagnostics
    that require a target are skipped (and listed in `checks_skipped`)
    when none was given, so "no findings" can be told apart from
    "not checked". A target column that does not exist is reported by
    TargetDiagnostic as a TARGET_NOT_FOUND finding, not raised here.

    Raises DiagnosticInputError if the dataset is structurally invalid.
    """

    def __init__(
        self,
        config: DiagnosticConfig | None = None,
        diagnostics: list[Diagnostic] | None = None,
    ) -> None:
        self._config = config or DiagnosticConfig()
        self._diagnostics = diagnostics if diagnostics is not None else default_diagnostics()

        names = [d.name for d in self._diagnostics]
        if len(names) != len(set(names)):
            raise ValueError("Diagnostic names must be unique.")

    def run(
        self,
        df: pd.DataFrame,
        target_column: str | None = None,
        dataset_id: str | None = None,
    ) -> DiagnosticReport:
        context = build_context(df, target_column, self._config)

        findings: list[DiagnosticFinding] = []
        checks_run: list[str] = []
        checks_skipped: list[str] = []

        for diagnostic in self._diagnostics:
            if diagnostic.requires_target and not context.has_target:
                checks_skipped.append(diagnostic.name)
                logger.info("Diagnostic skipped (no target) name=%s", diagnostic.name)
                continue

            logger.info("Diagnostic started name=%s", diagnostic.name)
            produced = diagnostic.diagnose(df, context)
            logger.info("Diagnostic completed name=%s findings=%s", diagnostic.name, len(produced))
            findings.extend(produced)
            checks_run.append(diagnostic.name)

        findings.sort(key=lambda f: (-f.severity.rank, f.issue_code, f.affected_columns))

        return DiagnosticReport(
            row_count=context.row_count,
            column_count=len(context.column_names),
            dataset_id=dataset_id,
            target_column=context.target_column,
            findings=findings,
            target_task=context.target_task,
            checks_run=checks_run,
            checks_skipped=checks_skipped,
        )