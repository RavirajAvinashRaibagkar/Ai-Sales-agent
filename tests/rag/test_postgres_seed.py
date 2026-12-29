import os
import uuid
from urllib.parse import urlparse

import pytest


@pytest.mark.asyncio
async def test_seed_twice_without_duplicates(monkeypatch, tmp_path):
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
    from app.config.settings import get_settings
    from app.rag.embeddings import MockEmbeddingService
    from scripts import rag_db

    engine = create_async_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    factory = async_sessionmaker(engine)
    monkeypatch.setattr(db_session, "get_session_factory", lambda: factory)
    monkeypatch.setattr(rag_db, "get_session_factory", lambda: factory)
    monkeypatch.setattr(rag_db, "create_embedding_service", lambda: MockEmbeddingService(
        get_settings().rag.embedding_dimensions
    ))
    organization = f"seed_test_{uuid.uuid4().hex}"
    (tmp_path / "guide.txt").write_text("Sales reporting guide", encoding="utf-8")
    try:
        await rag_db.seed(tmp_path, organization)
        await rag_db.seed(tmp_path, organization)
        async with factory() as session:
            assert await session.scalar(select(func.count()).select_from(RagDocument).where(
                RagDocument.organization_id == organization
            )) == 1
            assert await session.scalar(select(func.count()).select_from(RagDocumentChunk).where(
                RagDocumentChunk.organization_id == organization
            )) == 1
        from app.rag.retrieval.vector_store import PostgreSQLDocumentStore

        await PostgreSQLDocumentStore(organization).delete_document("doc_guide")
    finally:
        await engine.dispose()
