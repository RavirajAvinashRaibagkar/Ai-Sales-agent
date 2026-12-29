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
    db_path = (tmp_path / "bug3.db").as_posix()
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))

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
