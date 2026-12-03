from app.ml.dataset.diagnostics.constant_columns import ConstantColumnDiagnostic
from app.ml.dataset.diagnostics.duplicates import DuplicateDiagnostic
from app.ml.dataset.diagnostics.findings import Severity
from app.ml.dataset.diagnostics.missing_values import MissingValueDiagnostic
from app.ml.dataset.loader import DatasetLoader

CSV = (
    "age,income,country,churn\n"
    "21,25000,India,0\n"
    "25,,India,0\n"
    "42,75000,India,1\n"
    "42,75000,India,1\n"
)


def test_all_three_diagnostics_work_on_a_dataset_loaded_by_m4(tmp_path, make_context):
    path = tmp_path / "sample.csv"
    path.write_text(CSV, encoding="utf-8")

    df = DatasetLoader().load(str(path))  # the real M4 loader
    context = make_context(df)

    findings = []
    for diagnostic in (MissingValueDiagnostic(), DuplicateDiagnostic(), ConstantColumnDiagnostic()):
        findings.extend(diagnostic.diagnose(df, context))

    by_code = {f.issue_code: f for f in findings}
    assert set(by_code) == {"MISSING_VALUES", "DUPLICATE_ROWS", "CONSTANT_COLUMN"}

    assert by_code["MISSING_VALUES"].affected_columns == ["income"]
    assert by_code["MISSING_VALUES"].evidence["per_column"]["income"]["missing_percentage"] == 25.0
    assert by_code["MISSING_VALUES"].severity is Severity.HIGH
    assert by_code["DUPLICATE_ROWS"].evidence["duplicate_count"] == 1
    assert by_code["DUPLICATE_ROWS"].evidence["duplicate_percentage"] == 25.0
    assert by_code["CONSTANT_COLUMN"].affected_columns == ["country"]