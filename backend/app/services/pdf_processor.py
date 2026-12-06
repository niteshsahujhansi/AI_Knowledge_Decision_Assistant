"""PDF validation, page-aware text extraction, chunking, and tenant-scoped file storage.

Enforces mandatory assignment upload rules before indexing:
- Maximum `max_docs_per_org` (10) PDFs per organization (unless replacing an existing doc)
- Maximum `max_pdf_size_mb` (10 MB) and `max_pages_per_pdf` (20 pages)
- Magic `%PDF-` signature validation, empty-file rejection, encrypted PDF handling, and
  extractable-text verification (rejecting scanned image-only PDFs without OCR)
"""

from __future__ import annotations

import io
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List

from fastapi import HTTPException, status
from pypdf import PdfReader

from app.core.config import settings


logger = logging.getLogger("akda.pdf")


@dataclass
class ExtractedChunk:
    page_number: int
    chunk_index: int
    content: str


@dataclass
class ProcessedPDF:
    filename: str
    storage_path: str
    file_size_bytes: int
    page_count: int
    chunks: List[ExtractedChunk]


def sanitize_filename(filename: str) -> str:
    """Strip path segments and unsafe characters to prevent directory traversal on disk."""
    base = Path(filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def _split_page_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split a single PDF page into overlapping sentence-aligned chunks preserving page numbers."""
    normalized = re.sub(r"\r\n?", "\n", text)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    segments = re.split(r"(?<=[.!?])\s+|\n{2,}", normalized)
    chunks: List[str] = []
    current = ""

    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        if len(seg) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(seg):
                end = min(start + chunk_size, len(seg))
                chunks.append(seg[start:end].strip())
                if end >= len(seg):
                    break
                start = max(end - overlap, start + 1)
            continue

        candidate = f"{current} {seg}".strip() if current else seg
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                tail = current[-overlap:].strip() if overlap > 0 else ""
                current = f"{tail} {seg}".strip() if tail else seg
            else:
                current = seg

    if current.strip():
        chunks.append(current.strip())
    return chunks


def validate_and_process_pdf(
    org_id: int,
    raw_bytes: bytes,
    original_filename: str,
    existing_doc_count: int,
    replacing: bool = False,
) -> ProcessedPDF:
    """Validate mandatory limits, extract text per page, and save privately."""
    if not replacing and existing_doc_count >= settings.max_docs_per_org:
        logger.warning("PDF rejected (doc limit): org=%s existing=%s max=%s", org_id, existing_doc_count, settings.max_docs_per_org)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Document limit reached: maximum {settings.max_docs_per_org} PDF documents "
                "allowed per organization. Delete an existing document before uploading another."
            ),
        )

    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    file_size = len(raw_bytes)
    if file_size > settings.max_pdf_size_bytes:
        size_mb = file_size / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"PDF exceeds the {settings.max_pdf_size_mb} MB limit "
                f"(uploaded file is {size_mb:.2f} MB)."
            ),
        )

    safe_name = sanitize_filename(original_filename)
    if not original_filename.lower().endswith(".pdf") and not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only valid PDF (.pdf) documents are supported.",
        )

    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        logger.warning("PDF rejected (invalid header): org=%s filename=%r", org_id, safe_name)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file: missing %PDF header signature.",
        )

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Encrypted/password-protected PDFs are not supported. Please upload an unlocked PDF.",
                )
        page_count = len(reader.pages)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse PDF document (file may be corrupted): {exc}",
        )

    if page_count == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF has 0 pages.",
        )

    if page_count > settings.max_pages_per_pdf:
        logger.warning("PDF rejected (page limit): org=%s filename=%r pages=%s", org_id, safe_name, page_count)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"PDF exceeds the {settings.max_pages_per_pdf}-page limit "
                f"(document has {page_count} pages)."
            ),
        )

    extracted_chunks: List[ExtractedChunk] = []
    chunk_counter = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to extract text from page {page_idx}: {exc}",
            )
        for piece in _split_page_text(
            page_text,
            chunk_size=settings.chunk_size_chars,
            overlap=settings.chunk_overlap_chars,
        ):
            extracted_chunks.append(
                ExtractedChunk(
                    page_number=page_idx,
                    chunk_index=chunk_counter,
                    content=piece,
                )
            )
            chunk_counter += 1

    if not extracted_chunks:
        logger.warning("PDF rejected (no extractable text): org=%s filename=%r pages=%s", org_id, safe_name, page_count)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No extractable text found in this PDF. Scanned image-only PDFs without an OCR text layer "
                "cannot be indexed."
            ),
        )

    org_dir = Path(settings.upload_dir) / f"org_{org_id}"
    org_dir.mkdir(parents=True, exist_ok=True)
    disk_name = f"{uuid.uuid4().hex}_{safe_name}"
    storage_path = str(org_dir / disk_name)
    with open(storage_path, "wb") as f:
        f.write(raw_bytes)

    return ProcessedPDF(
        filename=safe_name,
        storage_path=storage_path,
        file_size_bytes=file_size,
        page_count=page_count,
        chunks=extracted_chunks,
    )


def remove_stored_file(storage_path: str) -> None:
    try:
        if storage_path and os.path.exists(storage_path):
            os.remove(storage_path)
    except OSError:
        pass
