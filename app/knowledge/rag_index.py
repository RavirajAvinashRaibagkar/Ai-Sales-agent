"""Connect knowledge documents to the persistent RAG index."""

import asyncio

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.config.settings import get_settings
from app.rag.ingestion.loader import LoadedDocument
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.retrieval.vector_store import PostgreSQLDocumentStore


def update_rag_index(organization_id: str, document_id: str, document=None) -> None:
    """Index a document or remove its index entries when document is absent."""
    async def update():
        engine = create_async_engine(get_settings().database.sqlalchemy_url, poolclass=NullPool)
        try:
            store = PostgreSQLDocumentStore(organization_id, async_sessionmaker(engine))
            if document is None:
                await store.delete_document(document_id)
                return
            result = await IngestionPipeline(store=store, organization_id=organization_id).ingest_document(
                LoadedDocument(
                    document_id=document_id,
                    title=document["title"],
                    content=document["text"],
                    source=f"knowledge:{document_id}",
                    doc_type=document["doc_type"],
                ),
                version_id=f"v{document['version']}",
            )
            if not result.success:
                raise RuntimeError("; ".join(result.errors))
        finally:
            await engine.dispose()

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(update())
