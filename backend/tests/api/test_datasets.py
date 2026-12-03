from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_CSV = b"age,income,city\n25,50000,Kanpur\n30,60000,Delhi\n45,80000,Mumbai\n"


def _create_project(name: str = "Dataset Test Project") -> str:
    response = client.post("/api/v1/projects", json={"name": name})
    return response.json()["id"]


def test_upload_dataset_success():
    project_id = _create_project()

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("sample.csv", VALID_CSV, "text/csv")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["project_id"] == project_id
    assert body["original_filename"] == "sample.csv"
    assert body["row_count"] == 3
    assert body["column_count"] == 3
    assert body["status"] == "UPLOADED"
    assert "file_path" not in body


def test_upload_dataset_to_nonexistent_project():
    fake_project_id = "00000000-0000-0000-0000-000000000000"

    response = client.post(
        f"/api/v1/projects/{fake_project_id}/datasets",
        files={"file": ("sample.csv", VALID_CSV, "text/csv")},
    )

    assert response.status_code == 404


def test_upload_non_csv_file_rejected():
    project_id = _create_project()

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("sample.txt", b"not a csv", "text/plain")},
    )

    assert response.status_code == 415


def test_upload_empty_csv_rejected():
    project_id = _create_project()

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("empty.csv", b"", "text/csv")},
    )

    assert response.status_code == 422


def test_upload_malformed_csv_rejected():
    project_id = _create_project()
    malformed = b"a,b\n1,2\n3,4,5,6\n"  # ragged rows -> pandas ParserError

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("broken.csv", malformed, "text/csv")},
    )

    assert response.status_code == 422


def test_get_dataset_by_id():
    project_id = _create_project()
    upload_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("sample.csv", VALID_CSV, "text/csv")},
    )
    dataset_id = upload_resp.json()["id"]

    response = client.get(f"/api/v1/datasets/{dataset_id}")
    assert response.status_code == 200
    assert response.json()["id"] == dataset_id


def test_get_nonexistent_dataset_returns_404():
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/datasets/{fake_id}")
    assert response.status_code == 404


def test_list_datasets_for_project():
    project_id = _create_project()
    client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("sample.csv", VALID_CSV, "text/csv")},
    )

    response = client.get(f"/api/v1/projects/{project_id}/datasets")
    assert response.status_code == 200
    datasets = response.json()
    assert len(datasets) >= 1
    assert all(d["project_id"] == project_id for d in datasets)


def test_list_datasets_for_nonexistent_project_returns_404():
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/projects/{fake_id}/datasets")
    assert response.status_code == 404


def test_delete_dataset():
    project_id = _create_project()
    upload_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("sample.csv", VALID_CSV, "text/csv")},
    )
    dataset_id = upload_resp.json()["id"]

    delete_resp = client.delete(f"/api/v1/datasets/{dataset_id}")
    assert delete_resp.status_code == 204

    get_resp = client.get(f"/api/v1/datasets/{dataset_id}")
    assert get_resp.status_code == 404