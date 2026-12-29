"""Knowledge Base REST router (folders, multi-file upload, zip import, chunks, reindex)."""

from __future__ import annotations

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.auth.deps import AuthUser, get_current_user, require_role
from app.knowledge.service import PayloadTooLargeError, knowledge_service
from app.rag.ingestion.loader import UnsupportedFileError

router = APIRouter(prefix="/api/v1/knowledge", tags=["Knowledge Base"])


class FolderCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=256)
    parent_id: str | None = None


class FolderRenameRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=256)


class DocumentMoveRequest(BaseModel):
    folder_id: str = Field(..., min_length=1, max_length=64)


@router.get("/tree")
def get_knowledge_tree(current_user: AuthUser = Depends(get_current_user)):
    folders = knowledge_service.get_tree(current_user.organization_id, current_user.user_id)
    return {"folders": folders, "total_folders": len(folders)}


@router.post("/folders", status_code=status.HTTP_201_CREATED)
def create_folder(
    payload: FolderCreateRequest,
    current_user: AuthUser = Depends(get_current_user),
):
    try:
        folder = knowledge_service.create_or_get_folder(
            organization_id=current_user.organization_id,
            name=payload.name,
            parent_id=payload.parent_id,
            user_id=current_user.user_id,
        )
        return {"folder": folder}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/folders/{folder_id}")
def rename_folder(
    folder_id: str,
    payload: FolderRenameRequest,
    current_user: AuthUser = Depends(get_current_user),
):
    try:
        folder = knowledge_service.rename_folder(
            current_user.organization_id, folder_id, payload.name
        )
        return {"folder": folder}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/folders/{folder_id}")
def delete_folder(
    folder_id: str,
    confirm: bool = Query(default=False),
    current_user: AuthUser = Depends(require_role("admin", "manager")),
):
    if not confirm:
        raise HTTPException(
            status_code=400, detail="Pass confirm=true to delete folder and its documents"
        )
    try:
        knowledge_service.delete_folder(current_user.organization_id, folder_id)
        return {"status": "deleted"}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    folder_id: str | None = Form(default=None),
    folder_name: str | None = Form(default=None),
    current_user: AuthUser = Depends(get_current_user),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")

    created: list[dict] = []
    skipped: list[dict[str, str]] = []
    first_error: tuple[int, str] | None = None

    for upload in files:
        filename = upload.filename or "document.txt"
        raw = await upload.read()
        try:
            doc = knowledge_service.save_uploaded_document(
                organization_id=current_user.organization_id,
                user_id=current_user.user_id,
                filename=filename,
                raw_bytes=raw,
                folder_id=folder_id,
                folder_name=folder_name,
            )
            created.append(doc)
        except PayloadTooLargeError as exc:
            first_error = first_error or (413, str(exc))
            skipped.append({"filename": filename, "reason": str(exc)})
        except UnsupportedFileError as exc:
            first_error = first_error or (415, str(exc))
            skipped.append({"filename": filename, "reason": str(exc)})
        except LookupError as exc:
            first_error = first_error or (404, str(exc))
            skipped.append({"filename": filename, "reason": str(exc)})
        except ValueError as exc:
            first_error = first_error or (400, str(exc))
            skipped.append({"filename": filename, "reason": str(exc)})

    if not created and first_error is not None:
        raise HTTPException(status_code=first_error[0], detail=first_error[1])

    for doc in created:
        background_tasks.add_task(
            knowledge_service.ingest_document, doc["id"], current_user.organization_id
        )

    return {
        "documents": created,
        "total": len(created),
        "skipped": skipped,
        "skipped_count": len(skipped),
    }


@router.post("/import-zip", status_code=status.HTTP_201_CREATED)
async def import_zip(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
):
    raw = await file.read()
    try:
        result = await run_in_threadpool(
            knowledge_service.import_zip,
            organization_id=current_user.organization_id,
            user_id=current_user.user_id,
            zip_bytes=raw,
        )
        docs = result["documents"]
        failed = result.get("failed", [])
        skipped = result["skipped"]
        return {
            "documents": docs,
            "total": len(docs),
            "failed": failed,
            "failed_count": len(failed),
            "skipped": skipped,
            "skipped_count": len(skipped),
        }
    except PayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid zip archive: {exc}") from exc


@router.get("/documents/{doc_id}")
def get_document(doc_id: str, current_user: AuthUser = Depends(get_current_user)):
    doc = knowledge_service.get_document(current_user.organization_id, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.get("/documents/{doc_id}/content")
def get_document_content(doc_id: str, current_user: AuthUser = Depends(get_current_user)):
    try:
        return knowledge_service.get_document_content(current_user.organization_id, doc_id)
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: str, current_user: AuthUser = Depends(get_current_user)):
    try:
        chunks = knowledge_service.get_document_chunks(current_user.organization_id, doc_id)
        return {"document_id": doc_id, "chunks": chunks, "total": len(chunks)}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/documents/{doc_id}/download")
def download_document(doc_id: str, current_user: AuthUser = Depends(get_current_user)):
    try:
        filename, mime, raw = knowledge_service.get_document_download(
            current_user.organization_id, doc_id
        )
        return Response(
            content=raw,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/documents/{doc_id}/reindex")
def reindex_document(
    doc_id: str,
    background_tasks: BackgroundTasks,
    current_user: AuthUser = Depends(get_current_user),
):
    try:
        doc = knowledge_service.mark_for_reindex(current_user.organization_id, doc_id)
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    background_tasks.add_task(
        knowledge_service.ingest_document, doc_id, current_user.organization_id
    )
    return {"status": "reindexing", "document_id": doc_id, "document": doc}


@router.patch("/documents/{doc_id}")
def move_document(
    doc_id: str,
    payload: DocumentMoveRequest,
    current_user: AuthUser = Depends(get_current_user),
):
    try:
        doc = knowledge_service.move_document(
            current_user.organization_id, doc_id, payload.folder_id
        )
        return {"document": doc}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: str,
    current_user: AuthUser = Depends(require_role("admin", "manager")),
):
    try:
        knowledge_service.delete_document(current_user.organization_id, doc_id)
        return {"status": "deleted"}
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
