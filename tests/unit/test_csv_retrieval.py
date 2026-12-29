"""Unit tests for CSV self-contained row extraction and IDF-weighted knowledge search."""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import pytest

from app.agents.intelligence.agent import SalesIntelligenceAgent
from app.knowledge.service import KnowledgeService
from app.rag.ingestion.loader import extract_text_from_bytes
from app.schemas import IntelligenceResult, RetrievalMethod, SourceType
from app.tools.rag.tool import RAGTool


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


@pytest.mark.asyncio
async def test_500_row_csv_ingestion_retrieval_and_intelligence_prompt(
    tmp_path, monkeypatch
) -> None:
    db_path = (tmp_path / "csv_500.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))

    # Generate a 500-row CSV where row 347 has a specific rare account
    lines = ["Account,Owner,AnnualRevenue,Segment"]
    for i in range(1, 501):
        if i == 347:
            lines.append("Kestrel Dynamics,Nandini Rao,485000,Enterprise")
        else:
            lines.append(f"Account-{i:03d},Rep-{i:03d},{10000 + i * 100},MidMarket")
    csv_bytes = ("\ufeff" + "\n".join(lines)).encode("utf-8")

    # Package inside a ZIP under a company folder and import alongside an invalid file
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Portfolio/accounts_500.csv", csv_bytes)
        zf.writestr("Portfolio/ignored.xlsx", b"binary-excel")
        zf.writestr("Portfolio/bad_encoding.csv", b"Company,Note\nCafe,\x81\x8d\x8f\x90\x9d")

    service = KnowledgeService()
    report = service.import_zip(
        organization_id="org_csv_500",
        user_id="user_1",
        zip_bytes=buf.getvalue(),
    )

    assert len(report["documents"]) == 1
    doc = report["documents"][0]
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] > 10

    skipped_map = {item["filename"]: item["reason"] for item in report["skipped"]}
    assert "Portfolio/ignored.xlsx" in skipped_map
    assert ".xlsx" in skipped_map["Portfolio/ignored.xlsx"]
    assert "Portfolio/bad_encoding.csv" in skipped_map
    assert "UTF-8" in skipped_map["Portfolio/bad_encoding.csv"]

    # Confirm extracted chunks use "column = value" rather than "column: value"
    stored_chunks = service.get_document_chunks("org_csv_500", doc["id"])
    assert len(stored_chunks) > 10
    assert any(
        "Account = Kestrel Dynamics | Owner = Nandini Rao" in c["content"] for c in stored_chunks
    )
    assert all("Account: Kestrel Dynamics" not in c["content"] for c in stored_chunks)

    # Query via RAGTool + SalesIntelligenceAgent and verify the retrieved row reaches the LLM prompt
    captured_prompts: list[str] = []

    class _FakeLLM:
        async def structured_generate(self, messages, output_schema, system_prompt=None, **kwargs):
            captured_prompts.append(messages[0]["content"])
            return IntelligenceResult(
                summary="Kestrel Dynamics is owned by Nandini Rao with AnnualRevenue of 485000.",
                insights=[],
                crm_facts={},
                document_facts=[
                    "Account = Kestrel Dynamics | Owner = Nandini Rao | AnnualRevenue = 485000"
                ],
                recommended_actions=["Follow up with Nandini Rao."],
            )

    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaFakeKeyForTestOnly12345")
    from app.config.settings import get_settings

    get_settings.cache_clear()
    try:
        rag_tool = RAGTool()
        agent = SalesIntelligenceAgent(rag_tool=rag_tool, llm_service=_FakeLLM())
        res = await agent.analyze(
            query="Who is the owner and annual revenue for Kestrel Dynamics?",
            organization_id="org_csv_500",
        )
    finally:
        monkeypatch.setenv("GOOGLE_API_KEY", " ")
        get_settings.cache_clear()

    assert len(captured_prompts) == 1
    assert "Kestrel Dynamics" in captured_prompts[0]
    assert "Nandini Rao" in captured_prompts[0]
    assert "485000" in captured_prompts[0]
    assert "Kestrel Dynamics" in res.summary
    assert "Nandini Rao" in res.summary
    assert any(ev.retrieval_method == RetrievalMethod.HYBRID for ev in res.evidence)
    assert any("Kestrel Dynamics" in ev.content for ev in res.evidence)
    assert any(ins.source_type == SourceType.DOCUMENT for ins in res.insights)
