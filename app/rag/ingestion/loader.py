"""Document loaders and validators for RAG ingestion (.md, .txt, .pdf, .docx, .csv, .json)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".csv": "text/csv",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".json": "application/json",
}


class UnsupportedFileError(ValueError):
    """Raised when extension or magic bytes do not match an allowed format."""


_BINARY_SIGNATURES = (
    b"PK\x03\x04",
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF8",
    b"MZ",
    b"\x7fELF",
)


def _looks_binary(content: bytes) -> bool:
    if not content:
        return False
    if content.startswith(_BINARY_SIGNATURES) or b"\x00\x00" in content:
        return True
    sample = content[:4096]
    ctrl_count = sum(1 for b in sample if b < 32 and b not in (9, 10, 13, 0))
    return ctrl_count > max(2, int(len(sample) * 0.05))


def _decode_text_payload(filename: str, content: bytes, ext: str) -> str:
    if _looks_binary(content):
        raise UnsupportedFileError(f"Binary content is not allowed for '{filename}'")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as utf_exc:
        if ext in {".csv", ".txt"}:
            try:
                return content.decode("cp1252")
            except UnicodeDecodeError as cp_exc:
                raise UnsupportedFileError(
                    f"Text file '{filename}' could not be decoded as UTF-8 or cp1252"
                ) from cp_exc
        raise UnsupportedFileError(f"Text file '{filename}' must be UTF-8 encoded") from utf_exc


def detect_and_validate_file(filename: str, content: bytes) -> tuple[str, str]:
    """Validate extension and inspect magic bytes/payload. Returns (ext, canonical_mime)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise UnsupportedFileError("File extension is .pdf but magic bytes do not match PDF")
    elif ext in {".docx", ".xlsx"}:
        if not content.startswith(b"PK\x03\x04"):
            raise UnsupportedFileError(
                f"File extension is {ext} but magic bytes do not match Office Open XML/ZIP"
            )
    else:
        text = _decode_text_payload(filename, content, ext)
        if ext == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise UnsupportedFileError(f"Invalid JSON file '{filename}': {exc}") from exc

    return ext, ALLOWED_EXTENSIONS[ext]


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract clean text from supported document formats."""
    return _extract_raw_text_from_bytes(filename, content).replace("\x00", "")


def _extract_raw_text_from_bytes(filename: str, content: bytes) -> str:
    ext, _ = detect_and_validate_file(filename, content)

    if ext in {".md", ".txt"}:
        return _decode_text_payload(filename, content, ext)

    if ext == ".json":
        data = json.loads(_decode_text_payload(filename, content, ext))
        return json.dumps(data, indent=2, ensure_ascii=False)

    if ext == ".csv":
        # One block per row, with column names repeated, so the chunker can split
        # the file and every chunk stays understandable on its own.
        text = _decode_text_payload(filename, content, ext)
        rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
        if len(rows) < 2:
            return " | ".join(c.strip() for r in rows for c in r)
        header = [h.strip() for h in rows[0]]
        records = [
            " | ".join(
                f"{name} = {cell.strip()}" for name, cell in zip(header, row) if cell.strip()
            )
            for row in rows[1:]
        ]
        return "\n\n".join(records)

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append(f"## Page {idx}\n\n{extracted}")
        return "\n\n".join(pages)

    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(content))
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n\n".join(parts)

    if ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            sections: list[str] = []
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows = [
                    ["" if cell is None else str(cell).strip() for cell in row]
                    for row in ws.iter_rows(values_only=True)
                ]
                non_empty_rows = [r for r in rows if any(r)]
                if not non_empty_rows:
                    continue
                if len(non_empty_rows) == 1:
                    row_line = " | ".join(c for c in non_empty_rows[0] if c)
                    sections.append(f"## {sheet_name}\n\n{row_line}")
                    continue
                header = [h or f"col_{i + 1}" for i, h in enumerate(non_empty_rows[0])]
                records = [
                    " | ".join(f"{name} = {cell}" for name, cell in zip(header, row) if cell)
                    for row in non_empty_rows[1:]
                ]
                if records:
                    sections.append(f"## {sheet_name}\n\n" + "\n\n".join(records))
            return "\n\n".join(sections)
        finally:
            wb.close()

    raise UnsupportedFileError(f"Unsupported extension: {ext}")


class LoadedDocument:
    """Represents a raw document loaded into memory."""

    def __init__(
        self,
        document_id: str,
        title: str,
        content: str,
        source: str,
        doc_type: str = "markdown",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.document_id = document_id
        self.title = title
        self.content = content
        self.source = source
        self.doc_type = doc_type
        self.metadata = metadata or {}


class DocumentLoader:
    """Loads documents from files or directories."""

    @staticmethod
    def load_file(file_path: str | Path) -> LoadedDocument:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document file not found: {file_path}")

        content = extract_text_from_bytes(path.name, path.read_bytes())
        stem = path.stem.replace("_", " ").title()
        doc_id = f"doc_{path.stem}"

        return LoadedDocument(
            document_id=doc_id,
            title=stem,
            content=content,
            source=str(path),
            doc_type=path.suffix.lstrip("."),
            metadata={"file_name": path.name},
        )

    @staticmethod
    def list_files(dir_path: str | Path) -> list[Path]:
        path = Path(dir_path)
        files = sorted(
            f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
        ) if path.is_dir() else []
        if not files:
            raise ValueError(f"No supported documents found in {path}")
        return files

    @staticmethod
    def load_directory(dir_path: str | Path) -> list[LoadedDocument]:
        return [DocumentLoader.load_file(f) for f in DocumentLoader.list_files(dir_path)]
