"""API tests via FastAPI TestClient (sample documents preloaded)."""

import io

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_samples_loaded():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["documents"] >= 3
    assert data["chunks"] >= 3


def test_home_page_serves_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "IntelliDoc" in response.text


def test_ask_with_citation():
    response = client.post(
        "/api/ask",
        json={"question": "How many days of paid annual leave do employees receive?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "25 days" in data["answer"]
    assert data["citations"]
    assert data["citations"][0]["document_title"] == "Remote Work Policy"


def test_create_search_delete_document():
    text = (
        "Quantum computers use qubits and superposition to perform certain "
        "calculations far faster than classical computers. Error correction "
        "remains the central engineering challenge for quantum hardware. "
        "Superconducting qubits must be cooled near absolute zero."
    )
    created = client.post(
        "/api/documents", json={"title": "Quantum Notes", "text": text}
    )
    assert created.status_code == 201
    doc_id = created.json()["id"]

    answer = client.post(
        "/api/ask", json={"question": "What do quantum computers use?"}
    ).json()
    assert "qubits" in answer["answer"].lower()

    analysis = client.get(f"/api/documents/{doc_id}/analysis")
    assert analysis.status_code == 200
    assert analysis.json()["summary"]

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_upload_txt_document():
    content = (
        "Photosynthesis is how plants convert sunlight, water and carbon "
        "dioxide into oxygen and glucose. Chlorophyll in leaves absorbs "
        "mainly blue and red light, reflecting green light to our eyes."
    )
    response = client.post(
        "/api/documents/upload",
        files={"file": ("biology.txt", io.BytesIO(content.encode()), "text/plain")},
    )
    assert response.status_code == 201
    assert response.json()["chunk_count"] >= 1
    client.delete(f"/api/documents/{response.json()['id']}")


def test_upload_rejects_unsupported_type():
    response = client.post(
        "/api/documents/upload",
        files={"file": ("evil.exe", io.BytesIO(b"x" * 100), "application/octet-stream")},
    )
    assert response.status_code == 415


def test_validation_errors():
    assert client.post("/api/documents", json={"title": "", "text": "short"}).status_code == 422
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/api/analyze", json={"text": "too short"}).status_code == 422


def test_analyze_endpoint():
    text = (
        "Machine learning models improve with more data. Deep learning has "
        "transformed computer vision and natural language processing. "
        "Engineers must evaluate models carefully before deployment. "
        "Strong evaluation prevents costly failures in production systems."
    )
    response = client.post("/api/analyze", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["summary"]
    assert data["keywords"]
    assert data["stats"]["sentences"] == 4
