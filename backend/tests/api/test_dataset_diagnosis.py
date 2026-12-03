import hashlib
import os
import uuid as uuid_module

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.db.database import SessionLocal
from app.main import app
from app.models.dataset import Dataset

client = TestClient(app)

EXPECTED_WITH_TARGET = {
    "MISSING_VALUES",
    "DUPLICATE_ROWS",
    "CONSTANT_COLUMN",
    "NEAR_CONSTANT_COLUMN",
    "HIGH_CARDINALITY",
    "POTENTIAL_ID_COLUMN",
    "NUMERICAL_OUTLIERS",
    "CLASS_IMBALANCE",
}


def problem_csv() -> bytes:
    """200 rows built to trigger every dataset check plus class imbalance."""
    rows = []
    for i in range(192):
        income = 30000.0 + ((i * 37) % 40) * 1000
        if i in (60, 120, 180):
            income = 900000.0
        elif i % 16 == 3:
            income = np.nan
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
    rows += rows[:8]
    return pd.DataFrame(rows).to_csv(index=False).encode()


def _create_project() -> str:
    response = client.post("/api/v1/projects", json={"name": "Diagnosis Test Project"})
    return response.json()["id"]


def _upload(content: bytes, filename: str = "data.csv") -> str:
    project_id = _create_project()
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": (filename, content, "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _stored_path(dataset_id: str) -> str:
    db = SessionLocal()
    try:
        return db.get(Dataset, uuid_module.UUID(dataset_id)).file_path
    finally:
        db.close()


def _diagnose(dataset_id: str, **kwargs):
    return client.post(f"/api/v1/datasets/{dataset_id}/diagnose", **kwargs)


# --- success -------------------------------------------------------------

def test_diagnose_with_target_returns_full_report():
    dataset_id = _upload(problem_csv())

    response = _diagnose(dataset_id, json={"target_column": "default_status"})

    assert response.status_code == 200
    body = response.json()
    assert body["dataset_id"] == dataset_id
    assert body["row_count"] == 200
    assert body["column_count"] == 7
    assert body["target_column"] == "default_status"
    assert body["target_task"] == "classification"
    assert body["checks_skipped"] == []
    assert len(body["checks_run"]) == 9
    assert {f["issue_code"] for f in body["findings"]} == EXPECTED_WITH_TARGET
    assert body["total_findings"] == len(body["findings"]) == 8
    assert body["highest_severity"] == "MEDIUM"


def test_severity_counts_match_the_findings():
    dataset_id = _upload(problem_csv())

    body = _diagnose(dataset_id, json={"target_column": "default_status"}).json()

    counts = body["severity_counts"]
    assert set(counts) == {"critical", "high", "medium", "low", "info"}
    assert sum(counts.values()) == body["total_findings"]
    for name, count in counts.items():
        assert count == sum(1 for f in body["findings"] if f["severity"] == name.upper())


def test_findings_follow_the_finding_structure():
    dataset_id = _upload(problem_csv())

    body = _diagnose(dataset_id, json={"target_column": "default_status"}).json()

    for finding in body["findings"]:
        assert set(finding) == {
            "issue_code", "category", "severity", "title", "message",
            "affected_columns", "evidence",
        }
        assert finding["severity"] in {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert finding["category"] in {"DATA_QUALITY", "COLUMN_STRUCTURE", "TARGET"}
        assert isinstance(finding["evidence"], dict) and finding["evidence"]
    imbalance = next(f for f in body["findings"] if f["issue_code"] == "CLASS_IMBALANCE")
    assert imbalance["evidence"]["minority_class"]["count"] == 12


def test_diagnose_without_a_request_body_skips_target_checks():
    dataset_id = _upload(problem_csv())

    response = _diagnose(dataset_id)

    assert response.status_code == 200
    body = response.json()
    assert body["target_column"] is None
    assert body["target_task"] is None
    assert body["checks_skipped"] == ["target_validity", "class_imbalance"]
    assert "CLASS_IMBALANCE" not in {f["issue_code"] for f in body["findings"]}


def test_diagnose_with_empty_json_body_is_the_same_as_no_target():
    dataset_id = _upload(problem_csv())

    response = _diagnose(dataset_id, json={})

    assert response.status_code == 200
    assert response.json()["target_column"] is None


def test_diagnosis_leaves_the_stored_dataset_untouched():
    dataset_id = _upload(problem_csv())
    path = _stored_path(dataset_id)
    before = hashlib.sha256(open(path, "rb").read()).hexdigest()

    assert _diagnose(dataset_id, json={"target_column": "default_status"}).status_code == 200

    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == before


def test_repeated_diagnosis_gives_identical_results():
    dataset_id = _upload(problem_csv())

    first = _diagnose(dataset_id, json={"target_column": "default_status"}).json()
    second = _diagnose(dataset_id, json={"target_column": "default_status"}).json()

    assert first == second


# --- error cases ---------------------------------------------------------

def test_nonexistent_dataset_returns_404():
    response = _diagnose("00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_malformed_dataset_id_returns_422():
    response = client.post("/api/v1/datasets/not-a-uuid/diagnose")

    assert response.status_code == 422


def test_unknown_target_column_returns_422_with_available_columns():
    dataset_id = _upload(problem_csv())

    response = _diagnose(dataset_id, json={"target_column": "churn"})

    assert response.status_code == 422
    body = response.json()
    assert "churn" in body["detail"]
    assert "default_status" in body["available_columns"]
    assert len(body["available_columns"]) == 7


def test_blank_target_column_returns_422():
    dataset_id = _upload(problem_csv())

    response = _diagnose(dataset_id, json={"target_column": "   "})

    assert response.status_code == 422


def test_missing_physical_file_returns_422_with_error_code():
    dataset_id = _upload(problem_csv())
    os.remove(_stored_path(dataset_id))

    response = _diagnose(dataset_id)

    assert response.status_code == 422
    assert [e["code"] for e in response.json()["errors"]] == ["FILE_NOT_FOUND"]


def test_duplicate_column_names_return_422_with_error_code():
    dataset_id = _upload(b"age,income,income\n21,25000,25000\n30,40000,40000\n")

    response = _diagnose(dataset_id)

    assert response.status_code == 422
    assert [e["code"] for e in response.json()["errors"]] == ["DUPLICATE_COLUMN_NAMES"]


def test_header_only_dataset_returns_422_with_error_code():
    dataset_id = _upload(b"age,income,city\n")

    response = _diagnose(dataset_id)

    assert response.status_code == 422
    assert [e["code"] for e in response.json()["errors"]] == ["EMPTY_DATASET"]


# --- documentation and regression ---------------------------------------

def test_endpoint_is_documented_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]

    assert "post" in paths["/api/v1/datasets/{dataset_id}/diagnose"]


def test_existing_endpoints_still_work_after_diagnosis():
    dataset_id = _upload(problem_csv())
    _diagnose(dataset_id, json={"target_column": "default_status"})

    assert client.get("/api/v1/health").status_code == 200
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 200
    validation = client.get(f"/api/v1/datasets/{dataset_id}/validate")
    assert validation.status_code == 200
    assert validation.json()["valid"] is True