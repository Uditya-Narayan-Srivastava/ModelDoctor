import pandas as pd
import pytest

from app.ml.dataset.diagnostics.base import Diagnostic
from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import Category, DiagnosticFinding, Severity


def make_context(target_column: str | None = None) -> DiagnosticContext:
    return DiagnosticContext(
        config=DiagnosticConfig(),
        row_count=3,
        column_names=("age", "city", "churn"),
        numeric_columns=("age", "churn"),
        categorical_columns=("city",),
        target_column=target_column,
    )


class AlwaysFlagsDiagnostic(Diagnostic):
    name = "always_flags"

    def diagnose(self, df, context):
        return [
            DiagnosticFinding(
                issue_code="TEST_ISSUE",
                category=Category.DATA_QUALITY,
                severity=Severity.INFO,
                title="Test",
                message="Test finding.",
                affected_columns=list(df.columns),
                evidence={"row_count": context.row_count},
            )
        ]


class NeedsTargetDiagnostic(Diagnostic):
    name = "needs_target"
    requires_target = True

    def diagnose(self, df, context):
        return []


# --- Interface --------------------------------------------------------

def test_diagnostic_interface_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        Diagnostic()


def test_subclass_missing_diagnose_cannot_be_instantiated():
    class Incomplete(Diagnostic):
        name = "incomplete"

    with pytest.raises(TypeError):
        Incomplete()


def test_concrete_diagnostic_returns_findings():
    df = pd.DataFrame({"age": [1, 2, 3], "city": ["a", "b", "c"], "churn": [0, 1, 0]})
    findings = AlwaysFlagsDiagnostic().diagnose(df, make_context())

    assert len(findings) == 1
    assert findings[0].issue_code == "TEST_ISSUE"
    assert findings[0].affected_columns == ["age", "city", "churn"]


def test_requires_target_defaults_to_false():
    assert AlwaysFlagsDiagnostic.requires_target is False
    assert NeedsTargetDiagnostic.requires_target is True


def test_diagnostic_does_not_modify_the_dataframe():
    df = pd.DataFrame({"age": [1, 2, 3], "city": ["a", "b", "c"], "churn": [0, 1, 0]})
    before = df.copy(deep=True)

    AlwaysFlagsDiagnostic().diagnose(df, make_context())

    assert df.equals(before)


# --- Context ----------------------------------------------------------

def test_context_without_target():
    context = make_context()

    assert context.has_target is False
    assert context.feature_columns == ["age", "city", "churn"]


def test_context_with_target_excludes_it_from_features():
    context = make_context(target_column="churn")

    assert context.has_target is True
    assert context.feature_columns == ["age", "city"]
    assert context.feature_numeric_columns == ["age"]
    assert context.feature_categorical_columns == ["city"]