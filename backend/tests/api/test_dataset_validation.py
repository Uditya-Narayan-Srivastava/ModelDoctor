import os
import uuid as uuid_module

from fastapi.testclient import TestClient

from app.db.database import SessionLocal
from app.main import app
from app.models.dataset import Dataset

client = TestClient(app)

VALID_CSV = b"age,income,city\n25,50000,Kanpur\n30,60000,Delhi\n45,80000,Mumbai\n"
DUPLICATE_COLUMNS_CSV = b"age,income,income\n21,25000,25000\n30,40000,40000\n"


def _create_project() -> str:
    response = client.post("/api/v1/projects", json={"name": "Validation Test Project"})
    return response.json()["id"]


def _upload(project_id: str, filename: str, content: bytes) -> str:
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": (filename, content, "text/csv")},
    )
    return response.json()["id"]


def test_validate_valid_dataset():
    project_id = _create_project()
    dataset_id = _upload(project_id, "valid.csv", VALID_CSV)

    response = client.get(f"/api/v1/datasets/{dataset_id}/validate")

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["errors"] == []
    assert body["metadata"]["row_count"] == 3
    assert body["metadata"]["column_count"] == 3


def test_validate_nonexistent_dataset_returns_404():
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/datasets/{fake_id}/validate")
    assert response.status_code == 404


def test_validate_detects_duplicate_columns():
    project_id = _create_project()
    dataset_id = _upload(project_id, "dupes.csv", DUPLICATE_COLUMNS_CSV)

    response = client.get(f"/api/v1/datasets/{dataset_id}/validate")

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert "DUPLICATE_COLUMN_NAMES" in [e["code"] for e in body["errors"]]


def test_validate_handles_missing_physical_file():
    project_id = _create_project()
    dataset_id = _upload(project_id, "to_delete.csv", VALID_CSV)

    db = SessionLocal()
    try:
        dataset = db.get(Dataset, uuid_module.UUID(dataset_id))
        file_path = dataset.file_path
    finally:
        db.close()

    os.remove(file_path)

    response = client.get(f"/api/v1/datasets/{dataset_id}/validate")

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert "FILE_NOT_FOUND" in [e["code"] for e in body["errors"]]