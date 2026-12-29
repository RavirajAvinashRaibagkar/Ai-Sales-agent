import os
from urllib.parse import urlparse

import pytest


@pytest.mark.asyncio
async def test_postgres_document_upsert(monkeypatch):
    url = os.environ.get("PG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("PG_TEST_DATABASE_URL is not set")
    parsed = urlparse(url)
    if parsed.hostname != "127.0.0.1" or parsed.port != 5433 or parsed.path != "/sales_ai":
        pytest.fail("PostgreSQL tests require the local pgtest database on port 5433")

    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.database import session as db_session
    from app.database.models.orm_models import RagDocument, RagDocumentChunk
    from app.rag.ingestion.chunker import DocumentChunk
    from app.rag.retrieval.vector_store import PostgreSQLDocumentStore

    engine = create_async_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    monkeypatch.setattr(db_session, "get_session_factory", lambda: async_sessionmaker(engine))
    store = PostgreSQLDocumentStore("ingestion_test")
    chunk = DocumentChunk("c1", "d1", "v1", "test-source", "Guide", "Sales guide",
                          embedding=[1.0] + [0.0] * (store.dimension - 1))
    try:
        await store.add_chunks([chunk])
        await store.add_chunks([chunk])
        async with async_sessionmaker(engine)() as session:
            assert await session.scalar(select(func.count()).select_from(RagDocument).where(
                RagDocument.organization_id == store.organization_id)) == 1
            assert await session.scalar(select(func.count()).select_from(RagDocumentChunk).where(
                RagDocumentChunk.organization_id == store.organization_id)) == 1
        assert await store.delete_document("d1")
    finally:
        await engine.dispose()
