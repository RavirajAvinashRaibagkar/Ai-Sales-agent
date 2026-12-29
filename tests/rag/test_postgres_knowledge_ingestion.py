import os
import uuid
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
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    from app.config.settings import get_settings
    from app.knowledge.service import KnowledgeService

    get_settings.cache_clear()
    service = KnowledgeService()
    organization_id = f"postgres_text_ingestion_test_{uuid.uuid4().hex}"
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
        from sqlalchemy import func, select
        from app.database.api_store import get_session_factory
        from app.database.models.orm_models import RagDocument, RagDocumentChunk

        with get_session_factory()() as session:
            rag_id = session.scalar(select(RagDocument.id).where(
                RagDocument.organization_id == organization_id,
                RagDocument.source == f"knowledge:{doc['id']}",
            ))
            assert rag_id
            assert session.scalar(select(func.count()).select_from(RagDocumentChunk).where(
                RagDocumentChunk.organization_id == organization_id,
                RagDocumentChunk.document_id == rag_id,
            )) > 0
        service.delete_document(organization_id, doc["id"])
        with get_session_factory()() as session:
            assert session.scalar(select(RagDocument.id).where(
                RagDocument.organization_id == organization_id,
                RagDocument.id == rag_id,
            )) is None
        def fail_index(*args, **kwargs):
            raise RuntimeError("embedding unavailable")

        monkeypatch.setattr("app.knowledge.service.update_rag_index", fail_index)
        failed = service.save_uploaded_document(
            organization_id=organization_id, user_id=None, filename="retry.txt",
            raw_bytes=b"Retry this document",
        )
        result = service.ingest_document(failed["id"], organization_id, sync_lead=False)
        assert "RAG indexing failed" in result["error"]
        assert service.get_document_chunks(organization_id, failed["id"])
        from app.knowledge.rag_index import update_rag_index

        monkeypatch.setattr("app.knowledge.service.update_rag_index", update_rag_index)
        retried = service.ingest_document(failed["id"], organization_id, sync_lead=False)
        assert retried["error"] is None
        service.delete_document(organization_id, failed["id"])
    finally:
        get_settings.cache_clear()
