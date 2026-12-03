from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_create_project():
    response = client.post(
        "/api/v1/projects",
        json={"name": "Customer Churn Diagnosis", "description": "test"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Customer Churn Diagnosis"
    assert "id" in body
    assert "created_at" in body


def test_list_projects_includes_created_project():
    create_resp = client.post("/api/v1/projects", json={"name": "List Test Project"})
    project_id = create_resp.json()["id"]

    response = client.get("/api/v1/projects")
    assert response.status_code == 200
    ids = [p["id"] for p in response.json()]
    assert project_id in ids


def test_get_project_by_id():
    create_resp = client.post("/api/v1/projects", json={"name": "Get Test Project"})
    project_id = create_resp.json()["id"]

    response = client.get(f"/api/v1/projects/{project_id}")
    assert response.status_code == 200
    assert response.json()["id"] == project_id


def test_get_nonexistent_project_returns_404():
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/projects/{fake_id}")
    assert response.status_code == 404


def test_delete_project():
    create_resp = client.post("/api/v1/projects", json={"name": "Delete Test Project"})
    project_id = create_resp.json()["id"]

    delete_resp = client.delete(f"/api/v1/projects/{project_id}")
    assert delete_resp.status_code == 204

    get_resp = client.get(f"/api/v1/projects/{project_id}")
    assert get_resp.status_code == 404


def test_delete_nonexistent_project_returns_404():
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.delete(f"/api/v1/projects/{fake_id}")
    assert response.status_code == 404


def test_blank_name_is_rejected():
    response = client.post("/api/v1/projects", json={"name": "   "})
    assert response.status_code == 422


def test_missing_name_is_rejected():
    response = client.post("/api/v1/projects", json={"description": "no name field"})
    assert response.status_code == 422