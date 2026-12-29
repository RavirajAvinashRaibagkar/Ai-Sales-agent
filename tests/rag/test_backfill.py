from types import SimpleNamespace
import asyncio
import sys

import pytest

from scripts.backfill_knowledge_rag import backfill_documents


def test_backfill_reports_failed_documents():
    class Service:
        def ingest_document(self, document_id, organization_id, sync_lead):
            assert organization_id == "org"
            return {"status": "indexed", "error": "failed" if document_id == "b" else None}

    documents = [SimpleNamespace(id="a"), SimpleNamespace(id="b")]
    assert backfill_documents(documents, "org", Service()) == ["b"]


def test_seed_requires_organization_argument(monkeypatch):
    from scripts import rag_db

    async def unexpected_database_call():
        raise AssertionError("Argument validation must precede database access")

    monkeypatch.setattr(sys, "argv", ["rag_db", "seed", "--directory", "."])
    monkeypatch.setattr(rag_db, "verify_database", unexpected_database_call)
    with pytest.raises(SystemExit):
        asyncio.run(rag_db.main())
