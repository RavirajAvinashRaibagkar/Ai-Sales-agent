import os
from urllib.parse import urlparse

import pytest


def test_postgres_text_upload_ingestion(monkeypatch, tmp_path):
    url = os.environ.get("PG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("PG_TEST_DATABASE_URL is not set")
    parsed = urlparse(url)
    if parsed.hostname != "127.0.0.1" or parsed.port != 5433 or parsed.path != "/sales_ai":
        pytest.fail("PostgreSQL tests require the local pgtest database on port 5433")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("API_DATABASE_URL", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    from app.config.settings import get_settings
    from app.knowledge.service import KnowledgeService

    get_settings.cache_clear()
    service = KnowledgeService()
    organization_id = "postgres_text_ingestion_test"
    try:
        doc = service.save_uploaded_document(
            organization_id=organization_id,
            user_id=None,
            filename="guide.txt",
            raw_bytes=("# " + "H" * 600 + "\n\nSales\x00 guide").encode(),
        )
        result = service.ingest_document(doc["id"], organization_id, sync_lead=False)
        assert result["status"] == "indexed", result
        chunks = service.get_document_chunks(organization_id, doc["id"])
        assert chunks
        assert all("\x00" not in chunk["content"] for chunk in chunks)
        service.delete_document(organization_id, doc["id"])
    finally:
        get_settings.cache_clear()
