"""
M5.6 end-to-end tests: project -> upload -> M4 validation -> M5.5 diagnosis.

Dataset builders are plain pandas; every expected number in this file was
derived from the same data (independently recomputed with pandas where
the test says so), never hard-coded from the diagnostic code's own output.
"""
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# --- dataset builders ----------------------------------------------------

def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def workflow_df() -> pd.DataFrame:
    """400 rows (+20 duplicated) with every dataset issue and a ~11:1 target."""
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
                "churn": 1 if i % 12 == 0 else 0,
            }
        )
    rows += rows[:20]
    return pd.DataFrame(rows)


def clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20 + (i * 7) % 45 for i in range(60)],
            "city": ["Kanpur", "Delhi", "Mumbai"] * 20,
            "score": [float(i) for i in range(60)],
            "churn": [0, 1] * 30,
        }
    )


def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 31, 47, 52, 38],
            "city": ["Kanpur", "Delhi", "Kanpur", "Mumbai", "Delhi"],
            "churn": [0, 1, 0, 1, 0],
        }
    )


def regression_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"x": [float(i) for i in range(60)], "price": [1.5 + 0.37 * i for i in range(60)]}
    )


def single_class_df() -> pd.DataFrame:
    return pd.DataFrame({"x": [float(i) for i in range(60)], "churn": [0] * 60})


def imbalanced_df() -> pd.DataFrame:
    return pd.DataFrame({"x": [float(i) for i in range(100)], "churn": [0] * 90 + [1] * 10})


def target_missing_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [float(i) for i in range(100)],
            "churn": [0.0, 1.0] * 45 + [np.nan] * 10,
        }
    )


def unicode_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "आय (income)": [float(i) for i in range(60)],
            "लक्ष्य": [i % 2 for i in range(60)],
        }
    )


def wide_df() -> pd.DataFrame:
    data = {f"col_{i:03d}": ["a"] * 59 + ["b"] for i in range(120)}
    data["row"] = [float(i) for i in range(60)]
    data["churn"] = [i % 2 for i in range(60)]
    return pd.DataFrame(data)


# --- helpers --------------------------------------------------------------

def _create_project() -> str:
    response = client.post("/api/v1/projects", json={"name": "Diagnosis Workflow Test"})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(project_id: str, content: bytes, filename: str = "data.csv") -> dict:
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": (filename, content, "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _setup(content: bytes) -> tuple[str, str]:
    project_id = _create_project()
    return project_id, _upload(project_id, content)["id"]


def _diagnose(dataset_id: str, **kwargs):
    return client.post(f"/api/v1/datasets/{dataset_id}/diagnose", **kwargs)


def _report(df: pd.DataFrame, target: str | None) -> dict:
    _, dataset_id = _setup(csv_bytes(df))
    body = {"target_column": target} if target else {}
    response = _diagnose(dataset_id, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _codes(report: dict) -> set[str]:
    return {f["issue_code"] for f in report["findings"]}


def _by_code(report: dict) -> dict:
    return {f["issue_code"]: f for f in report["findings"]}


ZERO_COUNTS = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}


@pytest.fixture(scope="module")
def workflow():
    """One full project -> upload -> validate -> diagnose run, shared by several tests."""
    content = csv_bytes(workflow_df())
    project_id = _create_project()
    dataset = _upload(project_id, content)
    dataset_id = dataset["id"]
    validation = client.get(f"/api/v1/datasets/{dataset_id}/validate").json()
    response = _diagnose(dataset_id, json={"target_column": "churn"})
    assert response.status_code == 200, response.text
    return {
        "content": content,
        "project_id": project_id,
        "dataset": dataset,
        "validation": validation,
        "report": response.json(),
    }


# --- the full workflow ----------------------------------------------------

def test_workflow_produces_one_consistent_report(workflow):
    report, dataset, validation = workflow["report"], workflow["dataset"], workflow["validation"]

    assert validation["valid"] is True
    assert report["dataset_id"] == dataset["id"]
    assert report["row_count"] == dataset["row_count"] == validation["metadata"]["row_count"] == 420
    assert report["column_count"] == dataset["column_count"] == validation["metadata"]["column_count"] == 7
    assert report["target_column"] == "churn"
    assert report["target_task"] == "classification"
    assert report["checks_skipped"] == []
    assert len(report["checks_run"]) == 9
    assert _codes(report) == {
        "MISSING_VALUES", "DUPLICATE_ROWS", "CONSTANT_COLUMN", "NEAR_CONSTANT_COLUMN",
        "HIGH_CARDINALITY", "POTENTIAL_ID_COLUMN", "NUMERICAL_OUTLIERS", "CLASS_IMBALANCE",
    }


def test_workflow_severity_counts_match_the_returned_findings(workflow):
    report = workflow["report"]

    assert report["total_findings"] == len(report["findings"]) == 8
    assert report["severity_counts"] == {"critical": 0, "high": 0, "medium": 4, "low": 3, "info": 1}
    assert report["highest_severity"] == "MEDIUM"
    for name, count in report["severity_counts"].items():
        assert count == sum(1 for f in report["findings"] if f["severity"] == name.upper())


def test_workflow_findings_are_sorted_most_severe_first(workflow):
    order = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
    keys = [(-order[f["severity"]], f["issue_code"]) for f in workflow["report"]["findings"]]

    assert keys == sorted(keys)


def test_workflow_evidence_matches_an_independent_pandas_recomputation(workflow):
    df = pd.read_csv(io.BytesIO(workflow["content"]))
    findings = _by_code(workflow["report"])
    validation = workflow["validation"]["metadata"]

    duplicates = findings["DUPLICATE_ROWS"]["evidence"]
    assert duplicates["duplicate_count"] == int(df.duplicated().sum()) == validation["duplicate_row_count"] == 20
    assert duplicates["unique_row_count"] == len(df.drop_duplicates())

    expected_missing = {c: int(df[c].isna().sum()) for c in df.columns if c != "churn" and df[c].isna().any()}
    reported_missing = findings["MISSING_VALUES"]["evidence"]["per_column"]
    assert {c: v["missing_count"] for c, v in reported_missing.items()} == expected_missing

    classes = df["churn"].value_counts()
    imbalance = findings["CLASS_IMBALANCE"]["evidence"]
    assert imbalance["majority_class"]["count"] == int(classes.max())
    assert imbalance["minority_class"]["count"] == int(classes.min())
    assert imbalance["imbalance_ratio"] == round(classes.max() / classes.min(), 2)

    income = df["income"].dropna().to_numpy()
    q1, q3 = np.percentile(income, [25, 75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    outliers = findings["NUMERICAL_OUTLIERS"]["evidence"]["per_column"]["income"]
    assert outliers["outlier_count"] == int(((income < lower) | (income > upper)).sum()) == 3

    assert findings["CONSTANT_COLUMN"]["affected_columns"] == ["country"]
    assert findings["POTENTIAL_ID_COLUMN"]["affected_columns"] == ["customer_id"]
    assert findings["HIGH_CARDINALITY"]["affected_columns"] == ["branch"]
    assert findings["NEAR_CONSTANT_COLUMN"]["affected_columns"] == ["tier"]


def test_diagnosis_changes_no_stored_records(workflow):
    dataset_id, project_id = workflow["dataset"]["id"], workflow["project_id"]
    urls = [
        f"/api/v1/datasets/{dataset_id}",
        f"/api/v1/projects/{project_id}/datasets",
        f"/api/v1/datasets/{dataset_id}/validate",
    ]
    before = [client.get(url).json() for url in urls]

    assert _diagnose(dataset_id, json={"target_column": "churn"}).status_code == 200
    assert _diagnose(dataset_id).status_code == 200

    assert [client.get(url).json() for url in urls] == before


# --- dataset scenarios ----------------------------------------------------

def test_dataset_without_issues_returns_an_empty_clean_report():
    report = _report(clean_df(), "churn")

    assert report["findings"] == []
    assert report["total_findings"] == 0
    assert report["highest_severity"] is None
    assert report["severity_counts"] == ZERO_COUNTS
    assert len(report["checks_run"]) == 9


def test_very_small_dataset_is_diagnosed():
    report = _report(small_df(), "churn")

    assert report["row_count"] == 5
    assert report["column_count"] == 3
    assert report["total_findings"] == len(report["findings"]) == 0


def test_regression_target_skips_classification_checks():
    report = _report(regression_df(), "price")

    assert report["target_task"] == "regression"
    assert not {"CLASS_IMBALANCE", "TARGET_SINGLE_CLASS"} & _codes(report)
    assert report["total_findings"] == 0


def test_single_class_target_is_critical():
    report = _report(single_class_df(), "churn")

    assert _codes(report) == {"TARGET_SINGLE_CLASS"}
    assert report["highest_severity"] == "CRITICAL"
    assert report["severity_counts"] == {**ZERO_COUNTS, "critical": 1}
    assert report["findings"][0]["evidence"]["only_value"] == "0"


def test_imbalanced_target_reports_the_ratio():
    report = _report(imbalanced_df(), "churn")

    [finding] = report["findings"]
    assert finding["issue_code"] == "CLASS_IMBALANCE"
    assert finding["severity"] == "MEDIUM"
    assert finding["evidence"]["imbalance_ratio"] == 9.0
    assert finding["evidence"]["majority_class"]["count"] == 90
    assert finding["evidence"]["minority_class"]["count"] == 10


def test_target_with_missing_values_is_reported_without_a_false_imbalance():
    report = _report(target_missing_df(), "churn")

    assert _codes(report) == {"TARGET_MISSING"}
    finding = report["findings"][0]
    assert finding["severity"] == "HIGH"
    assert finding["evidence"]["missing_count"] == 10
    assert finding["evidence"]["missing_percentage"] == 10.0
    assert report["target_task"] == "classification"


def test_non_ascii_column_names_work_including_as_the_target():
    report = _report(unicode_df(), "लक्ष्य")

    assert report["target_column"] == "लक्ष्य"
    assert report["row_count"] == 60
    assert report["total_findings"] == 0


def test_wide_dataset_is_diagnosed_with_a_short_message():
    report = _report(wide_df(), "churn")

    finding = _by_code(report)["NEAR_CONSTANT_COLUMN"]
    assert len(finding["affected_columns"]) == 120
    assert len(finding["evidence"]["per_column"]) == 120
    assert "more" in finding["message"] and len(finding["message"]) < 400
    assert report["column_count"] == 122


def test_semicolon_delimited_file_is_read_as_a_single_column():
    # Documented limitation: only comma-separated files are supported.
    content = ("a;b;churn\n" + "\n".join(f"{i};{i * 2};{i % 2}" for i in range(30)) + "\n").encode()
    _, dataset_id = _setup(content)

    response = _diagnose(dataset_id)

    assert response.status_code == 200
    assert response.json()["column_count"] == 1


def test_index_style_blank_header_is_rejected_with_a_clear_code():
    content = (",age,income\n" + "\n".join(f"{i},{20 + i},{1000 + i}" for i in range(30)) + "\n").encode()
    _, dataset_id = _setup(content)

    response = _diagnose(dataset_id)

    assert response.status_code == 422
    assert [e["code"] for e in response.json()["errors"]] == ["INVALID_COLUMN_NAME"]


# --- malformed requests and wrong usage -----------------------------------

@pytest.fixture(scope="module")
def clean_dataset_id() -> str:
    return _setup(csv_bytes(clean_df()))[1]


@pytest.mark.parametrize(
    "body",
    [
        {"target_column": 123},
        {"target_column": ["churn"]},
        {"target_column": {"name": "churn"}},
        ["churn"],
        "churn",
    ],
)
def test_wrongly_typed_request_bodies_return_422(clean_dataset_id, body):
    response = _diagnose(clean_dataset_id, json=body)

    assert response.status_code == 422


def test_invalid_json_body_returns_422(clean_dataset_id):
    response = _diagnose(
        clean_dataset_id, content="{not valid json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_null_target_is_treated_as_no_target(clean_dataset_id):
    response = _diagnose(clean_dataset_id, json={"target_column": None})

    assert response.status_code == 200
    assert response.json()["target_column"] is None
    assert response.json()["checks_skipped"] == ["target_validity", "class_imbalance"]


def test_unknown_extra_fields_are_ignored(clean_dataset_id):
    response = _diagnose(clean_dataset_id, json={"target_column": "churn", "unexpected": True})

    assert response.status_code == 200
    assert response.json()["target_column"] == "churn"


def test_target_name_must_match_exactly(clean_dataset_id):
    response = _diagnose(clean_dataset_id, json={"target_column": "Churn"})

    assert response.status_code == 422
    assert "churn" in response.json()["available_columns"]


def test_diagnose_only_accepts_post(clean_dataset_id):
    response = client.get(f"/api/v1/datasets/{clean_dataset_id}/diagnose")

    assert response.status_code == 405


# --- lifecycle -------------------------------------------------------------

def test_deleted_dataset_can_no_longer_be_diagnosed():
    _, dataset_id = _setup(csv_bytes(clean_df()))
    assert _diagnose(dataset_id).status_code == 200

    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 204

    assert _diagnose(dataset_id).status_code == 404


def test_deleting_a_project_removes_its_datasets_from_diagnosis():
    project_id, dataset_id = _setup(csv_bytes(clean_df()))
    assert _diagnose(dataset_id).status_code == 200

    assert client.delete(f"/api/v1/projects/{project_id}").status_code == 204

    assert _diagnose(dataset_id).status_code == 404