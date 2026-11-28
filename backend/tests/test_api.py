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



def test_health_answers_while_analysis_runs(monkeypatch):
    """A slow analysis must not block /health: the host restarts the app if it does.

    Runs a real uvicorn server (one event loop, like production) in a thread.
    """
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    def slow_analyse(content, use_llm):
        time.sleep(2.0)
        return {"ok": True}

    monkeypatch.setattr(api, "analyse", slow_analyse)
    api._hits.clear()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api.app, port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)

    result: dict = {}

    def upload() -> None:
        result["r"] = httpx.post(f"{base}/api/analyze", files={"file": ("x.csv", b"a")},
                                 timeout=10)

    t = threading.Thread(target=upload)
    t.start()
    time.sleep(0.5)  # the upload is now inside slow_analyse
    t0 = time.monotonic()
    health = httpx.get(f"{base}/health", timeout=10)
    elapsed = time.monotonic() - t0
    t.join()
    server.should_exit = True
    api._hits.clear()
    assert health.status_code == 200
    assert elapsed < 1.0, f"/health took {elapsed:.1f}s while an analysis was running"
    assert result["r"].json() == {"ok": True}


def test_unexpected_llm_failure_falls_back_to_offline(generated, monkeypatch):
    df, _ = generated
    real = api.run_agent

    def flaky(frame, provider="env", drivers_result=None):
        if provider == "env":
            raise RuntimeError("boom")
        return real(frame, provider, drivers_result)

    monkeypatch.setattr(api, "run_agent", flaky)
    api._hits.clear()
    csv = synth.to_meta_export(df).to_csv(index=False).encode()
    r = client.post("/api/analyze?use_llm=true", files={"file": ("x.csv", csv, "text/csv")})
    assert r.status_code == 200
    rep = r.json()["report"]
    assert rep["writer"] == "offline" and "RuntimeError" in rep["llm_error"]
    api._hits.clear()
