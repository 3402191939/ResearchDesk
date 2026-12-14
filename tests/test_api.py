from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_task_rejects_empty_company():
    response = client.post(
        "/tasks",
        json={
            "company": "",
            "question": "What is the risks of cash flow?",
            "cutoff_date": "2026-10-31",
        },
    )

    assert response.status_code == 422


def test_list_tasks_rejects_zero_limit():
    response = client.get("/tasks?limit=0")

    assert response.status_code == 422