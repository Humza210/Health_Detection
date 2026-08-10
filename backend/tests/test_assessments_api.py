from datetime import datetime, timezone

import pytest


async def _auth(client, email="clinician@example.com"):
    await client.post("/api/v1/auth/register", json={"email": email, "password": "supersecret"})
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": "supersecret"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


async def _make_client(client, headers, pseudonym="Patient A"):
    r = await client.post("/api/v1/telehealth/clients", json={"pseudonym": pseudonym}, headers=headers)
    return r.json()["id"]


@pytest.mark.asyncio
async def test_create_and_list_assessment(client):
    headers = await _auth(client, "doc1@example.com")
    cid = await _make_client(client, headers)

    payload = {
        "client_id": cid,
        "measure": "phq9",
        "score": 12,
        "administered_at": datetime.now(timezone.utc).isoformat(),
        "notes": "intake visit",
    }
    r = await client.post("/api/v1/telehealth/assessments", json=payload, headers=headers)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["measure"] == "phq9"
    assert body["score"] == 12
    assert body["severity"] == "moderate"

    r = await client.get(f"/api/v1/telehealth/assessments?client_id={cid}", headers=headers)
    assert r.status_code == 200
    assert r.json()["total"] == 1


@pytest.mark.asyncio
async def test_assessment_rejects_out_of_range_score(client):
    headers = await _auth(client, "doc2@example.com")
    cid = await _make_client(client, headers)

    payload = {
        "client_id": cid,
        "measure": "phq9",
        "score": 99,  # too high for PHQ-9 (max 27)
        "administered_at": datetime.now(timezone.utc).isoformat(),
    }
    r = await client.post("/api/v1/telehealth/assessments", json=payload, headers=headers)
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_assessment_rejects_foreign_client_id(client):
    headers_a = await _auth(client, "doc_a3@example.com")
    headers_b = await _auth(client, "doc_b3@example.com")
    a_cid = await _make_client(client, headers_a)

    payload = {
        "client_id": a_cid,
        "measure": "gad7",
        "score": 8,
        "administered_at": datetime.now(timezone.utc).isoformat(),
    }
    r = await client.post("/api/v1/telehealth/assessments", json=payload, headers=headers_b)
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_client_trend_includes_assessment_series(client):
    headers = await _auth(client, "doc3@example.com")
    cid = await _make_client(client, headers)

    for measure, score in [("phq9", 12), ("gad7", 6)]:
        r = await client.post("/api/v1/telehealth/assessments", json={
            "client_id": cid,
            "measure": measure,
            "score": score,
            "administered_at": datetime.now(timezone.utc).isoformat(),
        }, headers=headers)
        assert r.status_code == 201

    r = await client.get(f"/api/v1/telehealth/clients/{cid}/trend", headers=headers)
    body = r.json()
    assert len(body["assessments"]) == 2
    measures = sorted([a["measure"] for a in body["assessments"]])
    assert measures == ["gad7", "phq9"]
