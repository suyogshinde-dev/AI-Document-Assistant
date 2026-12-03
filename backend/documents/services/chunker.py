"""Text chunking and database storage helpers for extracted PDF pages."""

from dataclasses import dataclass

from django.db import transaction

from documents.models import Document, DocumentChunk
from documents.services.pdf_extractor import PageText

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


@dataclass(frozen=True)
class ChunkData:
    """In-memory representation of a text chunk before saving to the database."""

    chunk_index: int
    page_number: int
    text: str


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks of approximately `chunk_size` characters.

    Prefers breaking on paragraph, line, or word boundaries so words are not split
    mid-character when a clean separator exists in the second half of the window.
    """
    if chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer.')
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError('chunk_overlap must be >= 0 and smaller than chunk_size.')

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    text_length = len(cleaned)
    start = 0

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            # Keep the split point far enough forward so the next overlapping window advances.
            min_split = max(start + chunk_overlap + 1, start + (chunk_size // 2))
            for separator in ('\n\n', '\n', ' '):
                split_pos = cleaned.rfind(separator, min_split, end)
                if split_pos != -1:
                    end = split_pos
                    break

        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Skip leading whitespace at the start of the next window if we split mid-gap.
        while next_start < text_length and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkData]:
    """Split each page's text into chunks while preserving page numbers and sequential indices."""
    all_chunks: list[ChunkData] = []
    chunk_index = 0

    for page in pages:
        page_chunks = split_text_into_chunks(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_text in page_chunks:
            all_chunks.append(
                ChunkData(
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    text=chunk_text,
                )
            )
            chunk_index += 1

    return all_chunks


def save_document_chunks(
    document: Document,
    pages: list[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Replace any existing chunks for `document` and save the newly generated chunks.

    Deleting prior chunks inside a transaction prevents duplicate chunks if the same
    document is processed again.
    """
    chunk_items = chunk_pages(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    with transaction.atomic():
        DocumentChunk.objects.filter(document=document).delete()

        if not chunk_items:
            return []

        chunk_objects = [
            DocumentChunk(
                document=document,
                chunk_index=item.chunk_index,
                page_number=item.page_number,
                text=item.text,
            )
            for item in chunk_items
        ]
        DocumentChunk.objects.bulk_create(chunk_objects)
        # Re-query so primary keys are populated on backends like MySQL where bulk_create omits IDs.
        return list(
            DocumentChunk.objects.filter(document=document).order_by('chunk_index')
        )
