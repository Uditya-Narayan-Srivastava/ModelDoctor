"""
Maintenance regression tests: deleting a project must also remove the CSV
files it uploaded, without ever touching files that belong to anything else.

Before the fix the database rows were cascaded but the files stayed on
disk forever. Order of operations under test: database first, files after.
"""
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from app.db.database import SessionLocal
from app.main import app
from app.models.dataset import Dataset
from app.repositories.project_repository import ProjectRepository

client = TestClient(app, raise_server_exceptions=False)

CSV = b"age,income,city\n25,50000,Kanpur\n30,60000,Delhi\n45,80000,Mumbai\n"


def _create_project(name: str = "Cleanup Test Project") -> str:
    response = client.post("/api/v1/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(project_id: str, content: bytes = CSV) -> str:
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": ("data.csv", content, "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _stored_path(dataset_id: str) -> str:
    """The file_path string exactly as stored in the database."""
    db = SessionLocal()
    try:
        return db.get(Dataset, uuid.UUID(dataset_id)).file_path
    finally:
        db.close()


def _add_dataset_row(project_id: str, file_path: str) -> None:
    db = SessionLocal()
    try:
        db.add(
            Dataset(
                project_id=uuid.UUID(project_id),
                original_filename="extra.csv",
                stored_filename=Path(file_path).name,
                file_path=file_path,
                file_size=1,
                file_type="csv",
                row_count=1,
                column_count=1,
                status="UPLOADED",
            )
        )
        db.commit()
    finally:
        db.close()


def _delete_project(project_id: str):
    return client.delete(f"/api/v1/projects/{project_id}")


# --- the orphaned-file problem --------------------------------------------

def test_deleting_a_project_removes_its_uploaded_files():
    project_id = _create_project()
    paths = [Path(_stored_path(_upload(project_id))) for _ in range(2)]
    assert all(p.is_file() for p in paths)

    assert _delete_project(project_id).status_code == 204

    assert not any(p.exists() for p in paths)
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def test_deleting_one_project_leaves_another_projects_files_and_data_intact():
    project_a, project_b = _create_project("Project A"), _create_project("Project B")
    a_path = Path(_stored_path(_upload(project_a)))
    b_dataset = _upload(project_b)
    b_path = Path(_stored_path(b_dataset))

    assert _delete_project(project_a).status_code == 204

    assert not a_path.exists()
    assert b_path.is_file()
    assert client.get(f"/api/v1/datasets/{b_dataset}").status_code == 200
    assert client.post(f"/api/v1/datasets/{b_dataset}/diagnose").status_code == 200

    assert _delete_project(project_b).status_code == 204
    assert not b_path.exists()


def test_a_file_still_referenced_by_another_dataset_is_kept_until_unreferenced():
    project_a, project_b = _create_project("Owner"), _create_project("Other")
    shared_raw = _stored_path(_upload(project_a))
    shared = Path(shared_raw)
    _add_dataset_row(project_b, shared_raw)  # a second record pointing at the same file

    assert _delete_project(project_a).status_code == 204
    assert shared.is_file()

    assert _delete_project(project_b).status_code == 204
    assert not shared.exists()


def test_files_outside_the_upload_directory_are_never_deleted(tmp_path):
    outside = tmp_path / "precious.csv"
    outside.write_bytes(CSV)
    project_id = _create_project()
    _add_dataset_row(project_id, str(outside))

    assert _delete_project(project_id).status_code == 204

    assert outside.read_bytes() == CSV


# --- failure handling ------------------------------------------------------

def test_already_missing_file_does_not_block_deletion():
    project_id = _create_project()
    path = Path(_stored_path(_upload(project_id)))
    path.unlink()

    assert _delete_project(project_id).status_code == 204

    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def test_filesystem_error_does_not_block_deletion(monkeypatch):
    project_id = _create_project()
    dataset_id = _upload(project_id)
    path = Path(_stored_path(dataset_id))
    real_unlink = Path.unlink

    def failing_unlink(self, *args, **kwargs):
        if self.name == path.name:
            raise PermissionError("simulated filesystem failure")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    try:
        response = _delete_project(project_id)
    finally:
        monkeypatch.undo()

    assert response.status_code == 204
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 404
    assert path.is_file()  # left behind (and logged), not silently lost
    path.unlink()


def test_database_failure_leaves_files_and_records_untouched(monkeypatch):
    project_id = _create_project()
    dataset_id = _upload(project_id)
    path = Path(_stored_path(dataset_id))

    def failing_delete(self, project):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(ProjectRepository, "delete", failing_delete)
    try:
        response = _delete_project(project_id)
    finally:
        monkeypatch.undo()

    assert response.status_code == 500
    assert path.is_file()
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 200
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 200

    assert _delete_project(project_id).status_code == 204
    assert not path.exists()


# --- unchanged behavior ----------------------------------------------------

def test_project_without_datasets_is_deleted_cleanly():
    project_id = _create_project()

    assert _delete_project(project_id).status_code == 204

    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def test_deleting_a_dataset_first_then_its_project_still_works():
    project_id = _create_project()
    dataset_id = _upload(project_id)
    path = Path(_stored_path(dataset_id))

    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 204
    assert not path.exists()

    assert _delete_project(project_id).status_code == 204