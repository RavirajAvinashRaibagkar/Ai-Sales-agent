"""Tenant-scoped Knowledge Base service with folder tree, background ingestion, and company-scoped RAG retrieval."""

from __future__ import annotations

import hashlib
import io
import math
import re
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select, update

from app.config.settings import get_settings
from app.database.api_store import get_session_factory
from app.database.models.orm_models import KnowledgeChunk, KnowledgeDocument, KnowledgeFolder
from app.knowledge.lead_extractor import sync_lead_from_document
from app.knowledge.rag_index import update_rag_index
from app.observability.logging import get_logger
from app.rag.ingestion.chunker import MarkdownSectionChunker
from app.rag.ingestion.loader import (
    UnsupportedFileError,
    detect_and_validate_file,
    extract_text_from_bytes,
)
from app.schemas import Evidence, RetrievalMethod
from app.services.storage import get_storage_backend, sanitize_filename, slugify_folder

logger = get_logger(__name__)


MAX_ZIP_ENTRIES = 200
MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024


class PayloadTooLargeError(ValueError):
    pass


class KnowledgeService:
    def ensure_general_folder(self, organization_id: str, user_id: str | None = None) -> None:
        factory = get_session_factory()
        with factory.begin() as session:
            existing_folder = session.scalar(
                select(KnowledgeFolder.id)
                .where(KnowledgeFolder.organization_id == organization_id)
                .limit(1)
            )
            if existing_folder:
                return
            general = KnowledgeFolder(
                id=f"fld_{uuid.uuid4().hex[:12]}",
                organization_id=organization_id,
                name="General",
                slug="general",
                parent_id=None,
                created_by=user_id,
            )
            session.add(general)

    def _folder_dict(self, folder: KnowledgeFolder, docs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": folder.id,
            "name": folder.name,
            "slug": folder.slug,
            "parent_id": folder.parent_id,
            "created_at": folder.created_at.isoformat() if folder.created_at else None,
            "document_count": len(docs),
            "documents": docs,
        }

    def _doc_dict(self, doc: KnowledgeDocument, folder_name: str = "") -> dict[str, Any]:
        return {
            "id": doc.id,
            "folder_id": doc.folder_id,
            "folder_name": folder_name,
            "filename": doc.filename,
            "doc_type": doc.doc_type,
            "mime": doc.mime,
            "size_bytes": doc.size_bytes,
            "sha256": doc.sha256,
            "status": doc.status,
            "error": doc.error,
            "chunk_count": doc.chunk_count,
            "version": doc.version,
            "uploaded_by": doc.uploaded_by,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
            "updated_at": doc.updated_at.isoformat() if doc.updated_at else None,
        }

    def get_tree(self, organization_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
        self.ensure_general_folder(organization_id, user_id)
        factory = get_session_factory()
        with factory() as session:
            folders = session.scalars(
                select(KnowledgeFolder)
                .where(KnowledgeFolder.organization_id == organization_id)
                .order_by(KnowledgeFolder.name)
            ).all()
            docs = session.scalars(
                select(KnowledgeDocument)
                .where(KnowledgeDocument.organization_id == organization_id)
                .order_by(KnowledgeDocument.filename, KnowledgeDocument.version.desc())
            ).all()
            folder_names = {f.id: f.name for f in folders}
            docs_by_folder: dict[str, list[dict[str, Any]]] = {f.id: [] for f in folders}
            for doc in docs:
                docs_by_folder.setdefault(doc.folder_id, []).append(
                    self._doc_dict(doc, folder_names.get(doc.folder_id, ""))
                )
            return [self._folder_dict(f, docs_by_folder.get(f.id, [])) for f in folders]

    def create_or_get_folder(
        self,
        *,
        organization_id: str,
        name: str,
        parent_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()[:256]
        if not clean_name:
            raise ValueError("Folder name cannot be empty")
        slug = slugify_folder(clean_name)[:256]
        factory = get_session_factory()
        with factory.begin() as session:
            existing = session.scalar(
                select(KnowledgeFolder).where(
                    KnowledgeFolder.organization_id == organization_id,
                    KnowledgeFolder.parent_id == parent_id,
                    KnowledgeFolder.slug == slug,
                )
            )
            if existing:
                return self._folder_dict(existing, [])
            if parent_id:
                parent = session.scalar(
                    select(KnowledgeFolder).where(
                        KnowledgeFolder.id == parent_id,
                        KnowledgeFolder.organization_id == organization_id,
                    )
                )
                if not parent:
                    raise LookupError("Parent folder not found")
            folder = KnowledgeFolder(
                id=f"fld_{uuid.uuid4().hex[:12]}",
                organization_id=organization_id,
                name=clean_name,
                slug=slug,
                parent_id=parent_id,
                created_by=user_id,
            )
            session.add(folder)
            session.flush()
            return self._folder_dict(folder, [])

    def rename_folder(self, organization_id: str, folder_id: str, new_name: str) -> dict[str, Any]:
        clean_name = new_name.strip()[:256]
        if not clean_name:
            raise ValueError("Folder name cannot be empty")
        new_slug = slugify_folder(clean_name)[:256]
        factory = get_session_factory()
        with factory.begin() as session:
            folder = session.scalar(
                select(KnowledgeFolder).where(
                    KnowledgeFolder.id == folder_id,
                    KnowledgeFolder.organization_id == organization_id,
                )
            )
            if not folder:
                raise LookupError("Folder not found")
            conflict = session.scalar(
                select(KnowledgeFolder).where(
                    KnowledgeFolder.organization_id == organization_id,
                    KnowledgeFolder.parent_id == folder.parent_id,
                    KnowledgeFolder.slug == new_slug,
                    KnowledgeFolder.id != folder_id,
                )
            )
            if conflict:
                raise ValueError(f"A folder named '{clean_name}' already exists")
            folder.name = clean_name
            folder.slug = new_slug
            chunks = session.scalars(
                select(KnowledgeChunk).where(
                    KnowledgeChunk.folder_id == folder_id,
                    KnowledgeChunk.organization_id == organization_id,
                )
            ).all()
            for chunk in chunks:
                chunk.folder_name = clean_name
            session.flush()
            return self._folder_dict(folder, [])

    def delete_folder(self, organization_id: str, folder_id: str) -> None:
        storage = get_storage_backend()
        factory = get_session_factory()
        with factory.begin() as session:
            folder = session.scalar(
                select(KnowledgeFolder).where(
                    KnowledgeFolder.id == folder_id,
                    KnowledgeFolder.organization_id == organization_id,
                )
            )
            if not folder:
                raise LookupError("Folder not found")
            docs = session.scalars(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.folder_id == folder_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            ).all()
            for doc in docs:
                storage.delete(doc.storage_path)
            session.execute(
                delete(KnowledgeChunk).where(
                    KnowledgeChunk.folder_id == folder_id,
                    KnowledgeChunk.organization_id == organization_id,
                )
            )
            session.execute(
                delete(KnowledgeDocument).where(
                    KnowledgeDocument.folder_id == folder_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            session.delete(folder)
        if get_settings().rag.storage_backend == "postgres":
            for doc in docs:
                update_rag_index(organization_id, doc.id)

    def save_uploaded_document(
        self,
        *,
        organization_id: str,
        user_id: str | None,
        filename: str,
        raw_bytes: bytes,
        folder_id: str | None = None,
        folder_name: str | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        max_bytes = settings.app.max_upload_size_mb * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise PayloadTooLargeError(
                f"File '{filename}' exceeds max upload size of {settings.app.max_upload_size_mb} MB"
            )

        safe_name = sanitize_filename(filename)
        ext, canonical_mime = detect_and_validate_file(safe_name, raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        # Resolve target folder
        if folder_id:
            factory = get_session_factory()
            with factory() as session:
                folder = session.scalar(
                    select(KnowledgeFolder).where(
                        KnowledgeFolder.id == folder_id,
                        KnowledgeFolder.organization_id == organization_id,
                    )
                )
                if not folder:
                    raise LookupError("Target folder not found")
                target_folder_id, target_folder_name, target_slug = (
                    folder.id,
                    folder.name,
                    folder.slug,
                )
        else:
            fld = self.create_or_get_folder(
                organization_id=organization_id,
                name=(folder_name or "General"),
                user_id=user_id,
            )
            target_folder_id, target_folder_name, target_slug = fld["id"], fld["name"], fld["slug"]

        factory = get_session_factory()
        with factory.begin() as session:
            # SHA-256 deduplication within same folder & filename
            duplicate = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.organization_id == organization_id,
                    KnowledgeDocument.folder_id == target_folder_id,
                    KnowledgeDocument.filename == safe_name,
                    KnowledgeDocument.sha256 == sha256,
                )
            )
            if duplicate:
                return self._doc_dict(duplicate, target_folder_name)

            max_ver = (
                session.scalar(
                    select(func.max(KnowledgeDocument.version)).where(
                        KnowledgeDocument.organization_id == organization_id,
                        KnowledgeDocument.folder_id == target_folder_id,
                        KnowledgeDocument.filename == safe_name,
                    )
                )
                or 0
            )
            next_ver = max_ver + 1
            rel_key = f"{organization_id}/{target_slug}/v{next_ver}_{safe_name}"
            storage_path = get_storage_backend().save_bytes(rel_key, raw_bytes)

            doc = KnowledgeDocument(
                id=f"kdoc_{uuid.uuid4().hex[:12]}",
                organization_id=organization_id,
                folder_id=target_folder_id,
                filename=safe_name,
                doc_type=ext.lstrip("."),
                mime=canonical_mime,
                size_bytes=len(raw_bytes),
                sha256=sha256,
                storage_path=storage_path,
                status="uploaded",
                chunk_count=0,
                version=next_ver,
                uploaded_by=user_id,
            )
            session.add(doc)
            session.flush()
            return self._doc_dict(doc, target_folder_name)

    def ingest_document(
        self,
        doc_id: str,
        organization_id: str,
        *,
        sync_lead: bool = True,
    ) -> dict[str, Any] | None:
        factory = get_session_factory()
        with factory.begin() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                return None
            folder = session.scalar(
                select(KnowledgeFolder).where(KnowledgeFolder.id == doc.folder_id)
            )
            folder_name = folder.name if folder else "General"
            doc.status = "processing"
            doc.error = None
            storage_path = doc.storage_path
            filename = doc.filename
            version = doc.version

        try:
            raw_bytes = get_storage_backend().read_bytes(storage_path)
            text = extract_text_from_bytes(filename, raw_bytes)
            if not text.strip():
                if Path(filename).suffix.lower() == ".pdf":
                    raise ValueError(
                        "PDF contains no extractable text (scanned images without OCR are not supported)"
                    )
                raise ValueError("Document contains no extractable text content")
            chunker = MarkdownSectionChunker(
                max_chunk_size=get_settings().rag.chunk_size,
                chunk_overlap=get_settings().rag.chunk_overlap,
            )
            chunks = chunker.chunk_document(
                document_id=doc_id,
                document_version_id=f"v{version}",
                source=f"{folder_name}/{filename}",
                title=Path(filename).stem.replace("_", " ").title(),
                text=text,
                base_metadata={"folder": folder_name, "organization_id": organization_id},
            )
            if not chunks:
                raise ValueError("Document produced no indexable text chunks")
            with factory.begin() as session:
                doc = session.scalar(
                    select(KnowledgeDocument).where(
                        KnowledgeDocument.id == doc_id,
                        KnowledgeDocument.organization_id == organization_id,
                    )
                )
                if not doc:
                    return None
                session.execute(
                    delete(KnowledgeChunk).where(
                        KnowledgeChunk.document_id == doc_id,
                        KnowledgeChunk.organization_id == organization_id,
                    )
                )
                safe_folder_name = folder_name[:256]
                for idx, ch in enumerate(chunks):
                    safe_section = ch.section[:512] if ch.section else None
                    session.add(
                        KnowledgeChunk(
                            id=f"{doc_id}:c{idx}",
                            document_id=doc_id,
                            organization_id=organization_id,
                            folder_id=doc.folder_id,
                            folder_name=safe_folder_name,
                            chunk_index=idx,
                            section=safe_section,
                            content=ch.content,
                            meta_data={
                                "source": f"{safe_folder_name}/{filename}",
                                "title": ch.title,
                                "folder": safe_folder_name,
                            },
                        )
                    )
                doc.status = "indexed"
                doc.chunk_count = len(chunks)
                doc.error = None
                session.flush()
                result_doc = self._doc_dict(doc, folder_name)

            if get_settings().rag.storage_backend == "postgres":
                try:
                    update_rag_index(organization_id, doc_id, {
                        "title": Path(filename).stem.replace("_", " ").title(),
                        "text": text,
                        "doc_type": doc.doc_type,
                        "version": version,
                    })
                except Exception as exc:
                    logger.error("RAG indexing failed", doc_id=doc_id, error=str(exc))
                    with factory.begin() as session:
                        session.execute(update(KnowledgeDocument).where(
                            KnowledgeDocument.id == doc_id,
                            KnowledgeDocument.organization_id == organization_id,
                        ).values(error=f"RAG indexing failed: {exc}"))
                    result_doc["error"] = f"RAG indexing failed: {exc}"

            if sync_lead:
                try:
                    sync_lead_from_document(
                        organization_id=organization_id,
                        folder_name=folder_name,
                        filename=filename,
                        text=text,
                        doc_id=doc_id,
                    )
                except Exception as lead_exc:
                    logger.warning(
                        "Lead extraction from knowledge document failed",
                        doc_id=doc_id,
                        error=str(lead_exc),
                    )
            return result_doc
        except Exception as exc:
            logger.error("Knowledge ingestion failed", doc_id=doc_id, error=str(exc))
            with factory.begin() as session:
                doc = session.scalar(
                    select(KnowledgeDocument).where(
                        KnowledgeDocument.id == doc_id,
                        KnowledgeDocument.organization_id == organization_id,
                    )
                )
                if doc:
                    doc.status = "failed"
                    doc.error = str(exc)
                    session.flush()
                    return self._doc_dict(doc, folder_name)
            return None

    def import_zip(
        self,
        *,
        organization_id: str,
        user_id: str | None,
        zip_bytes: bytes,
        max_entries: int = MAX_ZIP_ENTRIES,
        max_total_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    ) -> dict[str, Any]:
        imported: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            file_infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(file_infos) > max_entries:
                raise PayloadTooLargeError(
                    f"ZIP archive contains {len(file_infos)} entries; maximum allowed is {max_entries}"
                )
            total_uncompressed = 0
            for info in file_infos:
                if info.file_size > max_total_bytes:
                    raise PayloadTooLargeError(
                        f"ZIP entry '{info.filename}' exceeds max uncompressed size ({max_total_bytes} bytes)"
                    )
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p and p != "."]
                if not parts:
                    continue
                if any(p == ".." for p in parts):
                    skipped.append(
                        {"filename": info.filename, "reason": "Invalid or unsafe archive path"}
                    )
                    continue
                if len(parts) >= 2:
                    folder_name = parts[-2]
                    filename = parts[-1]
                else:
                    folder_name = "General"
                    filename = parts[0]
                try:
                    raw = zf.read(info)
                    total_uncompressed += len(raw)
                    if total_uncompressed > max_total_bytes:
                        raise PayloadTooLargeError(
                            f"ZIP total uncompressed size exceeds maximum ({max_total_bytes} bytes)"
                        )
                    doc = self.save_uploaded_document(
                        organization_id=organization_id,
                        user_id=user_id,
                        filename=filename,
                        raw_bytes=raw,
                        folder_name=folder_name,
                    )
                    self.ingest_document(doc["id"], organization_id, sync_lead=True)
                    refreshed = self.get_document(organization_id, doc["id"])
                    if refreshed:
                        if refreshed.get("status") == "failed":
                            failed.append(refreshed)
                        else:
                            imported.append(refreshed)
                except (UnsupportedFileError, PayloadTooLargeError, ValueError) as exc:
                    if (
                        isinstance(exc, PayloadTooLargeError)
                        and total_uncompressed > max_total_bytes
                    ):
                        raise
                    reason = str(exc)
                    skipped.append({"filename": info.filename, "reason": reason})
                    logger.warning(
                        "Skipped zip entry during import", entry=info.filename, reason=reason
                    )
        return {
            "documents": imported,
            "failed": failed,
            "failed_count": len(failed),
            "skipped": skipped,
        }

    def mark_for_reindex(self, organization_id: str, doc_id: str) -> dict[str, Any]:
        """Reset document status to processing before scheduling background re-ingestion."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        factory = get_session_factory()
        with factory.begin() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            folder = session.scalar(
                select(KnowledgeFolder).where(KnowledgeFolder.id == doc.folder_id)
            )
            doc.status = "processing"
            doc.error = None
            doc.updated_at = now
            session.flush()
            return self._doc_dict(doc, folder.name if folder else "General")

    def recover_stale_documents(self, max_age_seconds: int = 180) -> list[str]:
        """Atomically claim and re-ingest documents stuck in uploaded/processing across workers."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        cutoff = now - timedelta(seconds=max_age_seconds)
        factory = get_session_factory()
        with factory() as session:
            candidates = session.scalars(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.status.in_(("uploaded", "processing")),
                    (KnowledgeDocument.updated_at <= cutoff)
                    | (KnowledgeDocument.updated_at.is_(None)),
                )
            ).all()
            candidate_specs = [
                (d.id, d.organization_id, d.status, d.updated_at) for d in candidates
            ]

        claimed: list[tuple[str, str]] = []
        for doc_id, org_id, prev_status, prev_updated_at in candidate_specs:
            with factory.begin() as session:
                ts_filter = (
                    KnowledgeDocument.updated_at == prev_updated_at
                    if prev_updated_at is not None
                    else KnowledgeDocument.updated_at.is_(None)
                )
                res = session.execute(
                    update(KnowledgeDocument)
                    .where(
                        KnowledgeDocument.id == doc_id,
                        KnowledgeDocument.organization_id == org_id,
                        KnowledgeDocument.status == prev_status,
                        ts_filter,
                    )
                    .values(status="processing", updated_at=now)
                )
                if res.rowcount == 1:
                    claimed.append((doc_id, org_id))

        recovered_ids: list[str] = []
        for doc_id, org_id in claimed:
            logger.info(
                "Recovering stale knowledge document", doc_id=doc_id, organization_id=org_id
            )
            self.ingest_document(doc_id, org_id)
            recovered_ids.append(doc_id)
        return recovered_ids

    def get_document(self, organization_id: str, doc_id: str) -> dict[str, Any] | None:
        factory = get_session_factory()
        with factory() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                return None
            folder = session.scalar(
                select(KnowledgeFolder).where(KnowledgeFolder.id == doc.folder_id)
            )
            return self._doc_dict(doc, folder.name if folder else "")

    def get_document_content(self, organization_id: str, doc_id: str) -> dict[str, Any]:
        factory = get_session_factory()
        with factory() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            raw = get_storage_backend().read_bytes(doc.storage_path)
            text = extract_text_from_bytes(doc.filename, raw)
            return {"id": doc.id, "filename": doc.filename, "content": text}

    def get_document_chunks(self, organization_id: str, doc_id: str) -> list[dict[str, Any]]:
        factory = get_session_factory()
        with factory() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            rows = session.scalars(
                select(KnowledgeChunk)
                .where(
                    KnowledgeChunk.document_id == doc_id,
                    KnowledgeChunk.organization_id == organization_id,
                )
                .order_by(KnowledgeChunk.chunk_index)
            ).all()
            return [
                {
                    "chunk_id": ch.id,
                    "chunk_index": ch.chunk_index,
                    "section": ch.section,
                    "folder_name": ch.folder_name,
                    "content": ch.content,
                    "char_count": len(ch.content),
                }
                for ch in rows
            ]

    def get_document_download(self, organization_id: str, doc_id: str) -> tuple[str, str, bytes]:
        factory = get_session_factory()
        with factory() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            raw = get_storage_backend().read_bytes(doc.storage_path)
            return doc.filename, doc.mime, raw

    def move_document(
        self, organization_id: str, doc_id: str, target_folder_id: str
    ) -> dict[str, Any]:
        factory = get_session_factory()
        with factory.begin() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            folder = session.scalar(
                select(KnowledgeFolder).where(
                    KnowledgeFolder.id == target_folder_id,
                    KnowledgeFolder.organization_id == organization_id,
                )
            )
            if not folder:
                raise LookupError("Target folder not found")
            doc.folder_id = folder.id
            chunks = session.scalars(
                select(KnowledgeChunk).where(
                    KnowledgeChunk.document_id == doc_id,
                    KnowledgeChunk.organization_id == organization_id,
                )
            ).all()
            for ch in chunks:
                safe_folder = folder.name[:256]
                ch.folder_id = folder.id
                ch.folder_name = safe_folder
                meta = dict(ch.meta_data or {})
                meta["folder"] = safe_folder
                meta["source"] = f"{safe_folder}/{doc.filename}"
                ch.meta_data = meta
            session.flush()
            return self._doc_dict(doc, folder.name)

    def delete_document(self, organization_id: str, doc_id: str) -> None:
        factory = get_session_factory()
        with factory.begin() as session:
            doc = session.scalar(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.id == doc_id,
                    KnowledgeDocument.organization_id == organization_id,
                )
            )
            if not doc:
                raise LookupError("Document not found")
            get_storage_backend().delete(doc.storage_path)
            session.execute(
                delete(KnowledgeChunk).where(
                    KnowledgeChunk.document_id == doc_id,
                    KnowledgeChunk.organization_id == organization_id,
                )
            )
            session.delete(doc)
        if get_settings().rag.storage_backend == "postgres":
            update_rag_index(organization_id, doc_id)

    def search_org_knowledge(
        self,
        *,
        query: str,
        organization_id: str,
        company_hint: str | None = None,
        limit: int = 5,
    ) -> list[Evidence]:
        """Search tenant-scoped KnowledgeChunk rows, preferring matching company folders first."""
        factory = get_session_factory()
        with factory() as session:
            folders = session.scalars(
                select(KnowledgeFolder).where(KnowledgeFolder.organization_id == organization_id)
            ).all()
            chunks = session.scalars(
                select(KnowledgeChunk).where(KnowledgeChunk.organization_id == organization_id)
            ).all()

        if not chunks:
            return []

        query_lower = query.lower()
        hint_lower = (company_hint or "").lower()
        matched_folder_ids: set[str] = set()
        for fld in folders:
            fname = fld.name.lower()
            if fname == "general":
                continue
            if re.search(rf"\b{re.escape(fname)}\b", query_lower) or (
                hint_lower and re.search(rf"\b{re.escape(fname)}\b", hint_lower)
            ):
                matched_folder_ids.add(fld.id)

        stopwords = set(
            "a an and are at be by do does for from how in is it me of on or our "
            "tell that the their this to us was what when where which who with".split()
        )
        query_terms = set(re.findall(r"[a-z0-9]{2,}", query_lower)) - stopwords

        chunk_terms = [
            Counter(
                re.findall(
                    r"[a-z0-9]{2,}",
                    f"{ch.section or ''} {ch.folder_name} {ch.content}".lower(),
                )
            )
            for ch in chunks
        ]
        # Rare words (a company or person name) count for far more than common ones.
        idf = {
            t: math.log(1 + len(chunks) / (1 + sum(1 for c in chunk_terms if t in c)))
            for t in query_terms
        }

        scored: list[tuple[bool, float, KnowledgeChunk]] = []
        for ch, t_counts in zip(chunks, chunk_terms):
            overlap = sum(idf[t] for t in query_terms if t in t_counts)
            is_company_match = ch.folder_id in matched_folder_ids
            score = overlap + (2.0 if is_company_match else 0.0)
            if overlap > 0 or is_company_match:
                scored.append((is_company_match, score, ch))

        if not scored:
            return []

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top = scored[:limit]
        max_score = max((s for _, s, _ in top), default=1.0) or 1.0

        results: list[Evidence] = []
        for _, raw_score, ch in top:
            meta = dict(ch.meta_data or {})
            source = meta.get("source") or f"{ch.folder_name}/{ch.document_id}"
            title = meta.get("title") or ch.section or source
            rel_score = min(0.99, max(0.15, round(raw_score / max_score, 3)))
            results.append(
                Evidence(
                    evidence_id=f"ev_{uuid.uuid4().hex[:8]}",
                    document_id=ch.document_id,
                    chunk_id=ch.id,
                    source=source,
                    title=str(title),
                    content=ch.content,
                    relevance_score=rel_score,
                    retrieval_method=RetrievalMethod.HYBRID,
                    metadata={
                        "folder": ch.folder_name,
                        "section": ch.section,
                        "organization_id": organization_id,
                    },
                )
            )
        return results


knowledge_service = KnowledgeService()
