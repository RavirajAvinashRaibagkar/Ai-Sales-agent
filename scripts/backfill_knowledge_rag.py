"""Reindex existing knowledge documents into PostgreSQL RAG tables."""

import argparse

from sqlalchemy import select

from app.config.settings import get_settings
from app.database.api_store import get_session_factory
from app.database.models.orm_models import KnowledgeDocument, Organization
from app.knowledge.service import KnowledgeService


def backfill_documents(documents, organization_id, service) -> list[str]:
    failures = []
    for document in documents:
        result = service.ingest_document(document.id, organization_id, sync_lead=False)
        if not result or result["status"] != "indexed" or result.get("error"):
            failures.append(document.id)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--organization-id", required=True)
    args = parser.parse_args()
    if get_settings().rag.storage_backend != "postgres":
        parser.error("RAG_STORAGE_BACKEND must be postgres")
    with get_session_factory()() as session:
        organization = session.scalar(
            select(Organization.id).where(Organization.id == args.organization_id)
        )
        if not organization:
            parser.error("Organization not found")
        documents = session.scalars(select(KnowledgeDocument).where(
            KnowledgeDocument.organization_id == organization
        )).all()
    failures = backfill_documents(documents, organization, KnowledgeService())
    print(f"Processed {len(documents)} documents; {len(failures)} failed.")
    if failures:
        print("Failed document IDs:", ", ".join(failures))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
