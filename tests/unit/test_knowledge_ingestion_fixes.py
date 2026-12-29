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
