"""
Document chunking with section and source preservation.

Ensures no chunk loses its parent document_id, section title,
or provenance during ingestion.
"""

from __future__ import annotations

import re
from typing import Any


class DocumentChunk:
    """Represents an extracted chunk ready for embedding and storage."""

    def __init__(
        self,
        chunk_id: str,
        document_id: str,
        document_version_id: str,
        source: str,
        title: str,
        content: str,
        section: str | None = None,
        page: int | None = None,
        embedding: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.document_version_id = document_version_id
        self.source = source
        self.title = title
        self.content = content
        self.section = section
        self.page = page
        self.embedding = embedding or []
        self.metadata = metadata or {}


class MarkdownSectionChunker:
    """
    Chunks Markdown and structured documents by headings and paragraphs.

    Preserves section hierarchy so each chunk knows its context (e.g.
    'Pricing Guide > Enterprise Tier').
    """

    def __init__(
        self,
        max_chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> None:
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        document_id: str,
        document_version_id: str,
        source: str,
        title: str,
        text: str,
        base_metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """
        Split document into chunks based on markdown headers and paragraphs.
        """
        chunks: list[DocumentChunk] = []
        meta = base_metadata or {}

        # Split into sections based on markdown headers (# Header)
        header_pattern = re.compile(r"^(#{1,4}\s+.+)$", re.MULTILINE)
        parts = header_pattern.split(text)

        raw_sections: list[tuple[str, str]] = []

        if len(parts) <= 1:
            raw_sections.append((title, text))
        else:
            first_part = parts[0].strip()
            if first_part:
                raw_sections.append((title, first_part))

            idx = 1
            while idx < len(parts):
                sec_header = parts[idx].strip().lstrip("#").strip()
                sec_body = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
                raw_sections.append((sec_header, sec_body or sec_header))
                idx += 2

        chunk_idx = 0
        for section_name, section_text in raw_sections:
            if not section_text.strip():
                continue

            # If section is small enough, make single chunk
            if len(section_text) <= self.max_chunk_size:
                cid = f"chk_{document_id}_{chunk_idx:03d}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        document_id=document_id,
                        document_version_id=document_version_id,
                        source=source,
                        title=title,
                        section=section_name,
                        content=section_text.strip(),
                        metadata={
                            **meta,
                            "section": section_name,
                            "chunk_index": chunk_idx,
                        },
                    )
                )
                chunk_idx += 1
            else:
                # Split section text by paragraphs, then sentence/word boundaries for oversized paragraphs
                pieces: list[tuple[str, str]] = []
                for p in (p.strip() for p in section_text.split("\n\n") if p.strip()):
                    if len(p) <= self.max_chunk_size:
                        pieces.append((p, "\n\n"))
                    else:
                        for sub in self._split_oversized_block(p, self.max_chunk_size):
                            pieces.append((sub, " "))

                overlap_limit = max(0, min(self.chunk_overlap, self.max_chunk_size // 2))
                buffer = ""
                prev_chunk = ""

                for piece, sep in pieces:
                    candidate = f"{buffer}{sep}{piece}".strip() if buffer else piece
                    if len(candidate) <= self.max_chunk_size:
                        buffer = candidate
                    else:
                        if buffer:
                            cid = f"chk_{document_id}_{chunk_idx:03d}"
                            chunks.append(
                                DocumentChunk(
                                    chunk_id=cid,
                                    document_id=document_id,
                                    document_version_id=document_version_id,
                                    source=source,
                                    title=title,
                                    section=section_name,
                                    content=buffer,
                                    metadata={
                                        **meta,
                                        "section": section_name,
                                        "chunk_index": chunk_idx,
                                    },
                                )
                            )
                            chunk_idx += 1
                            prev_chunk = buffer

                        overlap = self._tail_overlap(prev_chunk, overlap_limit)
                        if overlap and len(overlap) + len(piece) + 1 <= self.max_chunk_size:
                            buffer = f"{overlap} {piece}".strip()
                        else:
                            buffer = piece

                if buffer:
                    cid = f"chk_{document_id}_{chunk_idx:03d}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            document_id=document_id,
                            document_version_id=document_version_id,
                            source=source,
                            title=title,
                            section=section_name,
                            content=buffer,
                            metadata={
                                **meta,
                                "section": section_name,
                                "chunk_index": chunk_idx,
                            },
                        )
                    )
                    chunk_idx += 1

        return chunks

    @staticmethod
    def _split_oversized_block(text: str, max_size: int) -> list[str]:
        """Split an oversized block on pipe-delimited CSV fields, sentences, then word boundaries."""
        if " = " in text and " | " in text:
            fields = [f.strip() for f in text.split(" | ") if f.strip()]
            packed: list[str] = []
            buf = ""
            for fld in fields:
                cand = f"{buf} | {fld}" if buf else fld
                if len(cand) <= max_size:
                    buf = cand
                else:
                    if buf:
                        packed.append(buf)
                    if len(fld) <= max_size:
                        buf = fld
                    else:
                        packed.extend(MarkdownSectionChunker._split_words(fld, max_size))
                        buf = ""
            if buf:
                packed.append(buf)
            if packed:
                return packed

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        out: list[str] = []
        buf = ""
        for sent in sentences:
            cand = f"{buf} {sent}" if buf else sent
            if len(cand) <= max_size:
                buf = cand
            else:
                if buf:
                    out.append(buf)
                if len(sent) <= max_size:
                    buf = sent
                else:
                    out.extend(MarkdownSectionChunker._split_words(sent, max_size))
                    buf = ""
        if buf:
            out.append(buf)
        return out or MarkdownSectionChunker._split_words(text, max_size)

    @staticmethod
    def _split_words(text: str, max_size: int) -> list[str]:
        words = text.split()
        out: list[str] = []
        buf = ""
        for word in words:
            if len(word) > max_size:
                if buf:
                    out.append(buf)
                    buf = ""
                for i in range(0, len(word), max_size):
                    out.append(word[i : i + max_size])
                continue
            cand = f"{buf} {word}" if buf else word
            if len(cand) <= max_size:
                buf = cand
            else:
                out.append(buf)
                buf = word
        if buf:
            out.append(buf)
        return out

    @staticmethod
    def _tail_overlap(text: str, overlap_size: int) -> str:
        if overlap_size <= 0 or not text:
            return ""
        if len(text) <= overlap_size:
            return text.strip()
        tail = text[-overlap_size:]
        m = re.search(r"\s+", tail)
        if m and m.end() < len(tail):
            return tail[m.end() :].strip()
        return tail.strip()
