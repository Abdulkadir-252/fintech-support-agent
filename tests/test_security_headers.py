"""Every response carries the security headers; the demo page also gets a content policy."""

from fastapi.testclient import TestClient

from app.main import app


def test_security_headers_on_pages_and_api():
    client = TestClient(app)
    for path in ("/", "/health"):
        res = client.get(path)
        assert res.headers["X-Content-Type-Options"] == "nosniff"
        assert res.headers["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in res.headers["Content-Security-Policy"]


def test_api_docs_keep_working_without_the_content_policy():
    res = TestClient(app).get("/docs")
    assert res.status_code == 200
    assert "Content-Security-Policy" not in res.headers
