"""Unit tests for Knowledge Base ingestion, chunking, encoding, and recovery fixes."""

from __future__ import annotations

import io

from pypdf import PdfWriter

from app.knowledge.service import KnowledgeService


def _blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_bug3_empty_and_scanned_pdf_marked_failed_never_indexed_with_zero_chunks(
    tmp_path, monkeypatch
) -> None:
    from app.config.settings import get_settings

    db_path = (tmp_path / "bug3.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        service = KnowledgeService()

        empty_doc = service.save_uploaded_document(
            organization_id="org_b3",
            user_id="u1",
            filename="blank.txt",
            raw_bytes=b"   \n\t  ",
        )
        res_empty = service.ingest_document(empty_doc["id"], "org_b3", sync_lead=False)
        assert res_empty is not None
        assert res_empty["status"] == "failed"
        assert res_empty["chunk_count"] == 0
        assert res_empty["error"]

        pdf_doc = service.save_uploaded_document(
            organization_id="org_b3",
            user_id="u1",
            filename="scan.pdf",
            raw_bytes=_blank_pdf_bytes(),
        )
        res_pdf = service.ingest_document(pdf_doc["id"], "org_b3", sync_lead=False)
        assert res_pdf is not None
        assert res_pdf["status"] == "failed"
        assert res_pdf["chunk_count"] == 0
        assert "text" in (res_pdf["error"] or "").lower()
    finally:
        get_settings.cache_clear()


def test_bug4_heading_only_markdown_keeps_heading_as_content() -> None:
    from app.rag.ingestion.chunker import MarkdownSectionChunker

    chunker = MarkdownSectionChunker(max_chunk_size=500, chunk_overlap=50)
    md = "# Executive Summary\n\n## Architecture Overview\n"
    chunks = chunker.chunk_document(
        document_id="doc_h",
        document_version_id="v1",
        source="headings.md",
        title="Headings",
        text=md,
    )
    assert len(chunks) == 2
    assert chunks[0].section == "Executive Summary"
    assert "Executive Summary" in chunks[0].content
    assert chunks[1].section == "Architecture Overview"
    assert "Architecture Overview" in chunks[1].content


def test_bug5_strips_nul_bytes_and_truncates_section_and_folder_name(tmp_path, monkeypatch) -> None:
    from app.config.settings import get_settings
    from app.rag.ingestion.loader import extract_text_from_bytes

    db_path = (tmp_path / "bug5.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        extracted = extract_text_from_bytes("nul.txt", b"Hello\x00 World\x00!")
        assert "\x00" not in extracted
        assert extracted == "Hello World!"

        long_heading = "H" * 700
        long_folder = "F" * 320
        md_bytes = f"# {long_heading}\n\nValid body\x00 content here.".encode("utf-8")

        service = KnowledgeService()
        doc = service.save_uploaded_document(
            organization_id="org_b5",
            user_id="u1",
            filename="long.md",
            raw_bytes=md_bytes,
            folder_name=long_folder,
        )
        res = service.ingest_document(doc["id"], "org_b5", sync_lead=False)
        assert res is not None
        assert res["status"] == "indexed"
        chunks = service.get_document_chunks("org_b5", doc["id"])
        assert len(chunks) >= 1
        assert "\x00" not in chunks[0]["content"]
        assert len(chunks[0]["section"]) <= 512
        assert len(chunks[0]["folder_name"]) <= 256
    finally:
        get_settings.cache_clear()


def test_bug6_recover_stale_documents_atomically_reingests_old_uploaded_and_processing(
    tmp_path, monkeypatch
) -> None:
    from datetime import datetime, timedelta, timezone
    from app.config.settings import get_settings
    from app.database.api_store import get_session_factory
    from app.database.models.orm_models import KnowledgeDocument

    db_path = (tmp_path / "bug6.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        service = KnowledgeService()
        stale_doc = service.save_uploaded_document(
            organization_id="org_b6",
            user_id="u1",
            filename="stale.txt",
            raw_bytes=b"Recovered enterprise sales playbook content.",
        )
        fresh_doc = service.save_uploaded_document(
            organization_id="org_b6",
            user_id="u1",
            filename="fresh.txt",
            raw_bytes=b"Just uploaded content still in flight.",
        )
        # Age only stale_doc back by 10 minutes
        old_ts = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=10)
        with get_session_factory().begin() as session:
            row = session.get(KnowledgeDocument, stale_doc["id"])
            row.status = "processing"
            row.updated_at = old_ts

        recovered = service.recover_stale_documents(max_age_seconds=180)
        assert stale_doc["id"] in recovered
        assert fresh_doc["id"] not in recovered

        # Running a second worker pass finds nothing left to claim
        recovered_second = service.recover_stale_documents(max_age_seconds=180)
        assert recovered_second == []

        refreshed_stale = service.get_document("org_b6", stale_doc["id"])
        assert refreshed_stale["status"] == "indexed"
        assert refreshed_stale["chunk_count"] >= 1
    finally:
        get_settings.cache_clear()


def test_bug7_long_paragraph_splits_on_sentence_word_boundaries_with_overlap() -> None:
    from app.rag.ingestion.chunker import MarkdownSectionChunker

    sentences = [
        f"Sentence {i:03d} explains enterprise governance and compliance controls in detail."
        for i in range(1, 90)
    ]
    long_para = " ".join(sentences)
    assert len(long_para) > 6000

    chunker = MarkdownSectionChunker(max_chunk_size=500, chunk_overlap=80)
    chunks = chunker.chunk_document(
        document_id="doc_long",
        document_version_id="v1",
        source="long_para.md",
        title="Long Doc",
        text=long_para,
    )
    assert len(chunks) >= 12
    assert all(len(ch.content) <= 500 for ch in chunks)
    # Adjacent chunks should share trailing-word overlap from the previous chunk
    tail_tokens = set(chunks[0].content[-80:].split())
    head_tokens = set(chunks[1].content[:100].split())
    assert tail_tokens & head_tokens

    # Very long single token-dense sentence without punctuation still splits cleanly <= max_chunk_size
    word_soup = " ".join(f"word{i:04d}" for i in range(250))
    soup_chunks = chunker.chunk_document(
        document_id="doc_soup",
        document_version_id="v1",
        source="soup.txt",
        title="Soup",
        text=word_soup,
    )
    assert len(soup_chunks) >= 4
    assert all(len(ch.content) <= 500 for ch in soup_chunks)


def test_bug8_cp1252_csv_and_txt_supported_while_binary_rejected() -> None:
    import pytest
    from app.rag.ingestion.loader import UnsupportedFileError, extract_text_from_bytes

    # Excel cp1252 CSV with smart punctuation, Euro sign (0x80), and accented character (0xE9)
    cp1252_csv = "Company,Contact,Budget\r\nCafé Europa,Renée,€12000\r\n".encode("cp1252")
    extracted_csv = extract_text_from_bytes("excel_export.csv", cp1252_csv)
    assert "Company = Café Europa" in extracted_csv
    assert "Contact = Renée" in extracted_csv
    assert "Budget = €12000" in extracted_csv

    cp1252_txt = "Enterprise quote — €50,000".encode("cp1252")
    extracted_txt = extract_text_from_bytes("notes.txt", cp1252_txt)
    assert "€50,000" in extracted_txt

    # Binary payload disguised as .csv or .txt must be rejected
    with pytest.raises(UnsupportedFileError):
        extract_text_from_bytes("fake.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x01\x02\x03\x04")
    with pytest.raises(UnsupportedFileError):
        extract_text_from_bytes("fake.txt", bytes(range(1, 32)) * 4)


def test_bug9_xlsx_multisheet_extraction_and_zip_import(tmp_path, monkeypatch) -> None:
    import zipfile
    import openpyxl
    from app.config.settings import get_settings
    from app.rag.ingestion.loader import ALLOWED_EXTENSIONS, extract_text_from_bytes

    assert ".xlsx" in ALLOWED_EXTENSIONS

    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "EnterpriseDeals"
    ws1.append(["Company", "Seats", "ARR"])
    ws1.append(["Northstar Health", 120, 144000])
    ws2 = wb.create_sheet("Contacts")
    ws2.append(["Name", "Role"])
    ws2.append(["Asha Verma", "VP Engineering"])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    xlsx_bytes = xlsx_buf.getvalue()

    extracted = extract_text_from_bytes("pipeline.xlsx", xlsx_bytes)
    assert "## EnterpriseDeals" in extracted
    assert "Company = Northstar Health | Seats = 120 | ARR = 144000" in extracted
    assert "## Contacts" in extracted
    assert "Name = Asha Verma | Role = VP Engineering" in extracted

    db_path = (tmp_path / "bug9.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("Northstar/pipeline.xlsx", xlsx_bytes)

        res = KnowledgeService().import_zip(
            organization_id="org_b9", user_id="u1", zip_bytes=zbuf.getvalue()
        )
        assert len(res["documents"]) == 1
        assert res["documents"][0]["status"] == "indexed"
        assert res["documents"][0]["chunk_count"] >= 2
    finally:
        get_settings.cache_clear()


def test_bug10_import_zip_separates_failed_docs_and_enforces_caps(tmp_path, monkeypatch) -> None:
    import zipfile
    import pytest
    from app.config.settings import get_settings
    from app.knowledge.service import PayloadTooLargeError

    db_path = (tmp_path / "bug10.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        service = KnowledgeService()

        # 1. ZIP with one valid doc and one empty/failed doc counts them separately
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("FolderA/valid.txt", b"Enterprise renewal schedule for FolderA.")
            zf.writestr("FolderA/empty.txt", b"   \n  ")
        report = service.import_zip(
            organization_id="org_b10", user_id="u1", zip_bytes=zbuf.getvalue()
        )
        assert len(report["documents"]) == 1
        assert report["documents"][0]["filename"] == "valid.txt"
        assert report["failed_count"] == 1
        assert report["failed"][0]["filename"] == "empty.txt"
        assert report["failed"][0]["status"] == "failed"

        # 2. Entry count cap
        zmany = io.BytesIO()
        with zipfile.ZipFile(zmany, "w") as zf:
            for idx in range(5):
                zf.writestr(f"Bulk/f{idx}.txt", b"ok")
        with pytest.raises(PayloadTooLargeError, match="entries"):
            service.import_zip(
                organization_id="org_b10",
                user_id="u1",
                zip_bytes=zmany.getvalue(),
                max_entries=3,
            )

        # 3. Total uncompressed size cap
        zbig = io.BytesIO()
        with zipfile.ZipFile(zbig, "w") as zf:
            zf.writestr("Bulk/a.txt", b"a" * 600)
            zf.writestr("Bulk/b.txt", b"b" * 600)
        with pytest.raises(PayloadTooLargeError, match="size"):
            service.import_zip(
                organization_id="org_b10",
                user_id="u1",
                zip_bytes=zbig.getvalue(),
                max_total_bytes=1000,
            )
    finally:
        get_settings.cache_clear()


def test_bug11_missing_local_file_returns_clear_upload_again_error(tmp_path, monkeypatch):
    """Bug 11: missing local disk file gives a clear 'file missing, upload again' error and boto3 is listed."""
    from pathlib import Path
    from app.config.settings import get_settings

    db_path = (tmp_path / "bug11.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    try:
        from fastapi.testclient import TestClient
        from fastapi_app import app
        from app.auth.deps import AuthUser, get_current_user

        service = KnowledgeService()
        doc = service.save_uploaded_document(
            organization_id="org_b11",
            user_id="u1",
            filename="ephemeral.txt",
            raw_bytes=b"Temporary disk document content.",
            folder_name="EphemeralCo",
        )
        for p in (tmp_path / "uploads").rglob("*"):
            if p.is_file():
                p.unlink()

        res = service.ingest_document(doc["id"], "org_b11", sync_lead=False)
        assert res["status"] == "failed"
        assert "file missing, upload again" in res["error"].lower()

        app.dependency_overrides[get_current_user] = lambda: AuthUser(
            user_id="u1",
            organization_id="org_b11",
            organization_name="Org B11",
            email="u1@b11.test",
            full_name="B11 User",
            role="admin",
        )
        try:
            with TestClient(app) as client:
                dl = client.get(f"/api/v1/knowledge/documents/{doc['id']}/download")
                assert dl.status_code == 404
                assert "file missing, upload again" in dl.json()["detail"].lower()

                ct = client.get(f"/api/v1/knowledge/documents/{doc['id']}/content")
                assert ct.status_code == 404
                assert "file missing, upload again" in ct.json()["detail"].lower()
        finally:
            app.dependency_overrides.clear()

        repo_root = Path(__file__).resolve().parents[2]
        reqs = (repo_root / "requirements.txt").read_text(encoding="utf-8")
        assert "boto3" in reqs
    finally:
        get_settings.cache_clear()


def test_bug12_search_org_knowledge_returns_empty_on_no_match_triggering_self_rag_fallback(
    tmp_path, monkeypatch
):
    """Bug 12: unrelated query must not return non-matching chunks, letting fallback + Self-RAG run."""
    import asyncio
    from app.config.settings import get_settings
    from app.tools.rag.tool import RAGTool

    db_path = (tmp_path / "bug12.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "memory")
    get_settings.cache_clear()
    try:
        service = KnowledgeService()
        doc = service.save_uploaded_document(
            organization_id="org_b12",
            user_id="u1",
            filename="acme_pricing.txt",
            raw_bytes=b"Acme Widget enterprise pricing starts at 500 dollars per year.",
            folder_name="Acme",
        )
        service.ingest_document(doc["id"], "org_b12", sync_lead=False)

        hits = service.search_org_knowledge(
            organization_id="org_b12",
            query="quantum astrophysics superconductor",
            limit=5,
        )
        assert hits == []

        rag_tool = RAGTool()
        result = asyncio.run(
            rag_tool.search(
                query="quantum astrophysics superconductor",
                organization_id="org_b12",
                limit=5,
            )
        )
        assert result.data["evidence"] == []
        assert result.data["is_sufficient"] is False
    finally:
        get_settings.cache_clear()


