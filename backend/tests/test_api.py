from fastapi.testclient import TestClient

from campaignsense import api, synth

client = TestClient(api.app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_demo_payload_shape():
    r = client.get("/api/demo")
    assert r.status_code == 200
    body = r.json()
    assert body["source_format"] == "meta"
    assert body["timeseries"] and body["anomalies"] and body["report"]["findings"]


def test_analyze_upload_and_validation_error(generated):
    df, _ = generated
    csv = synth.to_google_export(df).to_csv(index=False).encode()
    r = client.post("/api/analyze?use_llm=false", files={"file": ("x.csv", csv, "text/csv")})
    assert r.status_code == 200
    assert r.json()["source_format"] == "google"
    bad = client.post("/api/analyze", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert bad.status_code == 422


def test_rate_limit(generated, monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT", 1)
    api._hits.clear()
    files = {"file": ("x.csv", b"a,b\n1,2\n", "text/csv")}
    client.post("/api/analyze", files=files)
    r = client.post("/api/analyze", files=files)
    assert r.status_code == 429
    api._hits.clear()
