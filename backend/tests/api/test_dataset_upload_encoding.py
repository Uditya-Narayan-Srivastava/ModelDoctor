"""
Maintenance regression tests: CSV uploads in an unsupported text encoding.

Before the fix the upload service let pandas' UnicodeDecodeError escape,
so the endpoint answered HTTP 500. These tests use a client that returns
the 500 response instead of re-raising it, so a regression shows up as a
clear status mismatch (500 != 422) rather than a stack trace.
"""
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.database import SessionLocal
from app.main import app
from app.models.dataset import Dataset

client = TestClient(app, raise_server_exceptions=False)

_ROWS = "\n".join(f"{i},{1000 + i}" for i in range(5000))

UNDECODABLE = {
    "latin_1": ("name,city\n" + "\n".join(f"caf\xe9{i},Z\xfcrich" for i in range(30)) + "\n").encode("latin-1"),
    "cp1252_smart_quotes": ("name,note\n" + "\n".join(f"n{i},\u201cquoted\u201d" for i in range(30)) + "\n").encode("cp1252"),
    "utf_16_with_bom": "a,b\n1,2\n3,4\n".encode("utf-16"),
    "bad_byte_in_last_row": ("a,b\n" + _ROWS + "\n9999,caf").encode("utf-8") + b"\xe9\n",
    "bad_byte_in_header": b"na\xe9me,city\n1,2\n3,4\n",
}


def _create_project() -> str:
    response = client.post("/api/v1/projects", json={"name": "Encoding Test Project"})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(project_id: str, content: bytes, filename: str = "data.csv"):
    return client.post(
        f"/api/v1/projects/{project_id}/datasets",
        files={"file": (filename, content, "text/csv")},
    )


def _upload_dir_files() -> set[str]:
    directory = Path(get_settings().upload_directory)
    return {p.name for p in directory.glob("*")} if directory.exists() else set()


@pytest.mark.parametrize("name", list(UNDECODABLE))
def test_undecodable_upload_returns_422_instead_of_500(name):
    project_id = _create_project()

    response = _upload(project_id, UNDECODABLE[name])

    assert response.status_code == 422
    assert "UTF-8" in response.json()["detail"]
    assert "Traceback" not in response.text


@pytest.mark.parametrize("name", list(UNDECODABLE))
def test_rejected_upload_stores_nothing(name):
    project_id = _create_project()
    files_before = _upload_dir_files()

    _upload(project_id, UNDECODABLE[name])

    assert _upload_dir_files() == files_before
    listed = client.get(f"/api/v1/projects/{project_id}/datasets")
    assert listed.status_code == 200
    assert listed.json() == []


def test_valid_utf8_with_non_ascii_text_is_accepted_and_stored_unchanged():
    content = (
        "name,city\n" + "\n".join(f"caf\xe9{i},\u092d\u093e\u0930\u0924" for i in range(30)) + "\n"
    ).encode("utf-8")
    project_id = _create_project()

    response = _upload(project_id, content)

    assert response.status_code == 201
    body = response.json()
    assert body["row_count"] == 30
    assert body["column_count"] == 2
    db = SessionLocal()
    try:
        stored_path = db.get(Dataset, uuid.UUID(body["id"])).file_path
    finally:
        db.close()
    assert Path(stored_path).read_bytes() == content