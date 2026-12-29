"""Unit tests for CSV self-contained row extraction and IDF-weighted knowledge search."""

from __future__ import annotations

from types import SimpleNamespace

from app.knowledge.service import KnowledgeService
from app.rag.ingestion.loader import extract_text_from_bytes


def test_csv_loader_preserves_headers_per_row_and_strips_bom() -> None:
    csv_bytes = (
        "\ufeffCompany,Owner,Revenue\nAcme Robotics,Priya Shah,420000\nMeridian Bank,,900000\n"
    ).encode("utf-8")

    extracted = extract_text_from_bytes("accounts.csv", csv_bytes)
    blocks = extracted.split("\n\n")

    assert len(blocks) == 2
    assert blocks[0] == "Company = Acme Robotics | Owner = Priya Shah | Revenue = 420000"
    assert blocks[1] == "Company = Meridian Bank | Revenue = 900000"


def test_search_org_knowledge_prioritizes_rare_entity_terms(monkeypatch) -> None:
    service = KnowledgeService()

    chunks = [
        SimpleNamespace(
            id="c1",
            folder_id="f_gen",
            folder_name="General",
            document_id="d1",
            section="Row 1",
            content="Company = CommonCorp | Status = active enterprise customer account",
            meta_data={"source": "accounts.csv"},
            chunk_index=0,
        ),
        SimpleNamespace(
            id="c2",
            folder_id="f_gen",
            folder_name="General",
            document_id="d1",
            section="Row 2",
            content="Company = CommonCorp | Notes = enterprise customer deployment checklist",
            meta_data={"source": "accounts.csv"},
            chunk_index=1,
        ),
        SimpleNamespace(
            id="c3",
            folder_id="f_gen",
            folder_name="General",
            document_id="d1",
            section="Row 3",
            content="Company = ZephyrLabs | Status = customer",
            meta_data={"source": "accounts.csv"},
            chunk_index=2,
        ),
    ]
    folders = [SimpleNamespace(id="f_gen", name="General")]

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def scalars(self, stmt):
            sql = str(stmt)
            if "knowledge_folders" in sql:
                return SimpleNamespace(all=lambda: folders)
            return SimpleNamespace(all=lambda: chunks)

    monkeypatch.setattr("app.knowledge.service.get_session_factory", lambda: _FakeSession)

    results = service.search_org_knowledge(
        organization_id="org_test",
        query="What is the ZephyrLabs enterprise status",
        limit=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "c3"
