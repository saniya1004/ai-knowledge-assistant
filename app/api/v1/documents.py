"""
Document routes — /api/v1/documents
Handles file uploads and knowledge base management.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.v1.deps import get_request_id, verify_api_key
from app.core.config import settings
from app.core.exceptions import AppBaseError
from app.core.logging import get_logger
from app.core.schemas import DocumentResponse, DocumentStatus
from app.services.rag_pipeline import get_rag_pipeline

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: UploadFile = File(...),
    source_name: str = Form(default=""),
    description: str = Form(default=""),
    request_id: str = Depends(get_request_id),
    _: None = Depends(verify_api_key),
) -> DocumentResponse:
    """
    Upload and ingest a document into the knowledge base.
    Supported formats: PDF, TXT, MD, DOCX.
    """
    ext = (Path(file.filename or "").suffix.lstrip(".")).lower()
    if ext not in settings.allowed_extensions_list:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File type '.{ext}' not supported. Allowed: {settings.allowed_extensions_list}",
        )

    file_content = await file.read()
    size_mb = len(file_content) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size {size_mb:.1f}MB exceeds limit {settings.MAX_UPLOAD_SIZE_MB}MB",
        )

    file_id = str(uuid.uuid4())
    safe_name = source_name.strip() or Path(file.filename or "document").stem
    upload_path = Path(settings.upload_path) / f"{file_id}_{file.filename}"

    try:
        with open(upload_path, "wb") as f:
            f.write(file_content)

        pipeline = get_rag_pipeline()
        document_id, chunk_count = await pipeline.ingest_file(
            file_path=str(upload_path),
            source_name=safe_name,
        )

        logger.info(
            "Document ingested",
            document_id=document_id,
            source_name=safe_name,
            chunks=chunk_count,
            size_mb=round(size_mb, 2),
            request_id=request_id,
        )

        return DocumentResponse(
            document_id=document_id,
            source_name=safe_name,
            status=DocumentStatus.READY,
            chunk_count=chunk_count,
            created_at=datetime.utcnow(),
            metadata={"file_id": file_id, "size_mb": round(size_mb, 2)},
        )

    except AppBaseError:
        upload_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        upload_path.unlink(missing_ok=True)
        logger.error("Document ingestion failed", error=str(e), request_id=request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "INGEST_FAILED", "message": str(e)},
        )


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    document_id: str,
    request_id: str = Depends(get_request_id),
    _: None = Depends(verify_api_key),
) -> dict:
    """Remove a document and all its chunks from the knowledge base."""
    pipeline = get_rag_pipeline()
    removed = await pipeline.delete_document(document_id)
    logger.info(
        "Document deleted",
        document_id=document_id,
        chunks_removed=removed,
        request_id=request_id,
    )
    return {"deleted": True, "document_id": document_id, "chunks_removed": removed}