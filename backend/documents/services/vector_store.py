"""Local FAISS vector index builder and semantic similarity search service."""

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from django.conf import settings

from documents.models import DocumentChunk
from documents.services.embeddings import generate_embedding, generate_embeddings

INDEX_FILENAME = 'chunks.faiss'
MAPPING_FILENAME = 'chunk_ids.json'


class VectorStoreError(Exception):
    """Base error for FAISS index building and querying."""


class EmptyVectorIndexError(VectorStoreError):
    """Raised when no FAISS vector index exists or the index has zero entries."""


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary returned after building or rebuilding the FAISS index."""

    chunks_indexed: int
    dimension: int
    index_path: Path
    mapping_path: Path


@dataclass(frozen=True)
class SearchResult:
    """Single semantic search hit mapped back to a DocumentChunk."""

    chunk_id: int
    document_id: int
    document_title: str
    page_number: int
    chunk_index: int
    score: float
    text: str


def get_vectorstore_dir() -> Path:
    """Return the configured directory for local FAISS index files."""
    configured = getattr(settings, 'VECTORSTORE_DIR', None)
    if configured is not None:
        return Path(configured)
    return Path(settings.BASE_DIR) / 'vectorstore'


def get_index_paths() -> tuple[Path, Path]:
    """Return `(index_path, mapping_path)` inside the vectorstore directory."""
    vectorstore_dir = get_vectorstore_dir()
    return vectorstore_dir / INDEX_FILENAME, vectorstore_dir / MAPPING_FILENAME


def _to_normalized_float32(vectors: list[list[float]]) -> np.ndarray:
    """Convert embedding vectors to L2-normalized float32 arrays for cosine similarity."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise VectorStoreError('Embeddings must form a non-empty 2D array.')
    faiss.normalize_L2(array)
    return array


def build_faiss_index(batch_size: int = 32) -> IndexBuildResult:
    """
    Generate embeddings for all stored DocumentChunk rows and save a local FAISS index.

    Uses IndexFlatIP over L2-normalized vectors so inner product equals cosine similarity.
    """
    if batch_size <= 0:
        raise ValueError('batch_size must be a positive integer.')

    index_path, mapping_path = get_index_paths()
    chunks = list(DocumentChunk.objects.select_related('document').order_by('id'))

    if not chunks:
        # Remove any stale index files if all documents/chunks were deleted.
        index_path.unlink(missing_ok=True)
        mapping_path.unlink(missing_ok=True)
        return IndexBuildResult(
            chunks_indexed=0,
            dimension=0,
            index_path=index_path,
            mapping_path=mapping_path,
        )

    all_vectors: list[list[float]] = []
    chunk_ids: list[int] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_texts = [chunk.text for chunk in batch]
        batch_vectors = generate_embeddings(batch_texts)
        all_vectors.extend(batch_vectors)
        chunk_ids.extend(chunk.id for chunk in batch)

    matrix = _to_normalized_float32(all_vectors)
    dimension = int(matrix.shape[1])

    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    model_name = getattr(settings, 'OLLAMA_EMBED_MODEL', 'nomic-embed-text')
    mapping_payload = {
        'model': model_name,
        'dimension': dimension,
        'chunk_ids': chunk_ids,
    }
    mapping_path.write_text(json.dumps(mapping_payload, indent=2), encoding='utf-8')

    return IndexBuildResult(
        chunks_indexed=len(chunk_ids),
        dimension=dimension,
        index_path=index_path,
        mapping_path=mapping_path,
    )


def search_similar_chunks(
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
    min_score: float | None = None,
) -> list[SearchResult]:
    """
    Embed `query` via Ollama, search the local FAISS index, and return matching chunks.

    Optionally filters results to a specific `document_id` and/or `min_score`.
    """
    cleaned_query = (query or '').strip()
    if not cleaned_query:
        raise ValueError('Search query cannot be empty.')
    if top_k <= 0:
        raise ValueError('top_k must be a positive integer.')

    index_path, mapping_path = get_index_paths()
    if not index_path.exists() or not mapping_path.exists():
        raise EmptyVectorIndexError(
            'No vector index found. Upload PDF documents and run '
            '`python manage.py build_vector_index` first.'
        )

    index = faiss.read_index(str(index_path))
    try:
        mapping_data = json.loads(mapping_path.read_text(encoding='utf-8'))
        chunk_ids = mapping_data.get('chunk_ids', [])
    except (ValueError, OSError) as exc:
        raise VectorStoreError(f'Failed to read chunk ID mapping: {exc}') from exc

    if index.ntotal == 0 or not chunk_ids:
        raise EmptyVectorIndexError(
            'The vector index is empty. Upload PDF documents and run '
            '`python manage.py build_vector_index` first.'
        )

    if len(chunk_ids) != index.ntotal:
        raise VectorStoreError(
            'Vector index and chunk mapping are out of sync. '
            'Rebuild the index with `python manage.py build_vector_index`.'
        )

    query_embedding = generate_embedding(cleaned_query)
    query_matrix = _to_normalized_float32([query_embedding])

    if query_matrix.shape[1] != index.d:
        raise VectorStoreError(
            f'Query embedding dimension ({query_matrix.shape[1]}) does not match '
            f'FAISS index dimension ({index.d}). Rebuild the index first.'
        )

    # Search the full index when filtering by document_id so matching chunks are not missed.
    search_k = index.ntotal if document_id is not None else min(top_k, index.ntotal)
    scores, indices = index.search(query_matrix, search_k)

    matched_pairs: list[tuple[int, float]] = []
    for faiss_idx, score in zip(indices[0], scores[0]):
        if faiss_idx < 0 or faiss_idx >= len(chunk_ids):
            continue
        score_val = float(score)
        if min_score is not None and score_val < min_score:
            continue
        matched_pairs.append((int(chunk_ids[faiss_idx]), score_val))

    if not matched_pairs:
        return []

    queryset = DocumentChunk.objects.select_related('document').filter(
        id__in=[cid for cid, _ in matched_pairs]
    )
    if document_id is not None:
        queryset = queryset.filter(document_id=document_id)

    chunk_map = {chunk.id: chunk for chunk in queryset}

    results: list[SearchResult] = []
    for chunk_id, score in matched_pairs:
        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            continue
        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_title=chunk.document.title or chunk.document.file.name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=round(score, 4),
                text=chunk.text,
            )
        )
        if len(results) >= top_k:
            break

    return results
