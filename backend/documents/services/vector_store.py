"""Local FAISS vector index builder, incremental updater, and semantic search service."""

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from django.conf import settings

from documents.models import DocumentChunk
from documents.services.embeddings import generate_embedding, generate_embeddings

INDEX_FILENAME = 'chunks.faiss'
MAPPING_FILENAME = 'chunk_ids.json'

_INDEX_LOCK = threading.Lock()


class VectorStoreError(Exception):
    """Base error for FAISS index building and querying."""


class EmptyVectorIndexError(VectorStoreError):
    """Raised when no FAISS vector index exists or the index has zero entries."""


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary returned after building or updating the FAISS index."""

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


def _read_mapping_data(mapping_path: Path) -> dict:
    """Load and validate the JSON chunk ID mapping file."""
    try:
        data = json.loads(mapping_path.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        raise VectorStoreError(f'Failed to read chunk ID mapping: {exc}') from exc

    if not isinstance(data, dict) or not isinstance(data.get('chunk_ids'), list):
        raise VectorStoreError('Invalid chunk ID mapping format.')
    return data


def _save_index_and_mapping(
    index_path: Path,
    mapping_path: Path,
    index: faiss.Index,
    chunk_ids: list[int],
    model_name: str,
) -> None:
    """Write FAISS index and JSON mapping via temp files so both stay synchronized."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_index_path = index_path.with_suffix('.faiss.tmp')
    tmp_mapping_path = mapping_path.with_suffix('.json.tmp')

    mapping_payload = {
        'model': model_name,
        'dimension': int(index.d),
        'chunk_ids': chunk_ids,
    }

    try:
        faiss.write_index(index, str(tmp_index_path))
        tmp_mapping_path.write_text(
            json.dumps(mapping_payload, indent=2),
            encoding='utf-8',
        )
        os.replace(tmp_index_path, index_path)
        os.replace(tmp_mapping_path, mapping_path)
    except OSError as exc:
        raise VectorStoreError(f'Failed to persist FAISS index files: {exc}') from exc
    finally:
        tmp_index_path.unlink(missing_ok=True)
        tmp_mapping_path.unlink(missing_ok=True)


def _embed_chunks_in_batches(
    chunks: list[DocumentChunk],
    batch_size: int,
) -> tuple[np.ndarray, list[int]]:
    """Generate L2-normalized float32 embeddings for `chunks` in batches."""
    all_vectors: list[list[float]] = []
    chunk_ids: list[int] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_texts = [chunk.text for chunk in batch]
        batch_vectors = generate_embeddings(batch_texts)
        all_vectors.extend(batch_vectors)
        chunk_ids.extend(chunk.id for chunk in batch)

    matrix = _to_normalized_float32(all_vectors)
    return matrix, chunk_ids


def build_faiss_index(batch_size: int = 32) -> IndexBuildResult:
    """
    Generate embeddings for all stored DocumentChunk rows and rebuild the local FAISS index.

    Uses IndexFlatIP over L2-normalized vectors so inner product equals cosine similarity.
    """
    if batch_size <= 0:
        raise ValueError('batch_size must be a positive integer.')

    index_path, mapping_path = get_index_paths()
    chunks = list(DocumentChunk.objects.select_related('document').order_by('id'))

    if not chunks:
        with _INDEX_LOCK:
            index_path.unlink(missing_ok=True)
            mapping_path.unlink(missing_ok=True)
        return IndexBuildResult(
            chunks_indexed=0,
            dimension=0,
            index_path=index_path,
            mapping_path=mapping_path,
        )

    matrix, chunk_ids = _embed_chunks_in_batches(chunks, batch_size=batch_size)
    dimension = int(matrix.shape[1])

    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)

    model_name = getattr(settings, 'OLLAMA_EMBED_MODEL', 'nomic-embed-text')
    with _INDEX_LOCK:
        _save_index_and_mapping(index_path, mapping_path, index, chunk_ids, model_name)

    return IndexBuildResult(
        chunks_indexed=len(chunk_ids),
        dimension=dimension,
        index_path=index_path,
        mapping_path=mapping_path,
    )


def add_chunks_to_index(
    chunks: list[DocumentChunk],
    batch_size: int = 32,
) -> IndexBuildResult:
    """
    Incrementally embed `chunks` and append them to the existing FAISS index.

    - Creates a new FAISS index if none exists yet.
    - Skips chunk IDs already present in `chunk_ids.json` to prevent duplicates on retry.
    - Generates embeddings before mutating disk files so failures preserve existing data.
    """
    if batch_size <= 0:
        raise ValueError('batch_size must be a positive integer.')

    index_path, mapping_path = get_index_paths()
    if not chunks:
        return IndexBuildResult(
            chunks_indexed=0,
            dimension=0,
            index_path=index_path,
            mapping_path=mapping_path,
        )

    if any(chunk.id is None for chunk in chunks):
        raise VectorStoreError('All chunks must be saved with database IDs before indexing.')

    with _INDEX_LOCK:
        has_index = index_path.exists()
        has_mapping = mapping_path.exists()
        if has_index != has_mapping:
            raise VectorStoreError(
                'Vector index files are incomplete. '
                'Run `python manage.py build_vector_index` to rebuild.'
            )

        existing_ids: list[int] = []
        existing_dimension = 0
        if has_index and has_mapping:
            mapping_data = _read_mapping_data(mapping_path)
            existing_ids = mapping_data['chunk_ids']
            existing_index = faiss.read_index(str(index_path))
            if len(existing_ids) != existing_index.ntotal:
                raise VectorStoreError(
                    'Vector index and chunk mapping are out of sync. '
                    'Rebuild the index with `python manage.py build_vector_index`.'
                )
            existing_dimension = int(existing_index.d)

        existing_id_set = set(existing_ids)
        chunks_to_add = [chunk for chunk in chunks if chunk.id not in existing_id_set]

        if not chunks_to_add:
            return IndexBuildResult(
                chunks_indexed=0,
                dimension=existing_dimension,
                index_path=index_path,
                mapping_path=mapping_path,
            )

    # Generate embeddings outside the file lock; if Ollama fails, disk files stay untouched.
    new_matrix, new_chunk_ids = _embed_chunks_in_batches(
        chunks_to_add,
        batch_size=batch_size,
    )
    new_dimension = int(new_matrix.shape[1])
    model_name = getattr(settings, 'OLLAMA_EMBED_MODEL', 'nomic-embed-text')

    with _INDEX_LOCK:
        has_index = index_path.exists()
        has_mapping = mapping_path.exists()
        if has_index != has_mapping:
            raise VectorStoreError(
                'Vector index files are incomplete. '
                'Run `python manage.py build_vector_index` to rebuild.'
            )

        if has_index and has_mapping:
            mapping_data = _read_mapping_data(mapping_path)
            existing_ids = list(mapping_data['chunk_ids'])
            index = faiss.read_index(str(index_path))
            if len(existing_ids) != index.ntotal:
                raise VectorStoreError(
                    'Vector index and chunk mapping are out of sync. '
                    'Rebuild the index with `python manage.py build_vector_index`.'
                )
            if new_dimension != index.d:
                raise VectorStoreError(
                    f'New embedding dimension ({new_dimension}) does not match '
                    f'existing FAISS index dimension ({index.d}). Rebuild the index first.'
                )

            existing_id_set = set(existing_ids)
            keep_positions = [
                pos for pos, cid in enumerate(new_chunk_ids) if cid not in existing_id_set
            ]
            if not keep_positions:
                return IndexBuildResult(
                    chunks_indexed=0,
                    dimension=int(index.d),
                    index_path=index_path,
                    mapping_path=mapping_path,
                )

            filtered_matrix = new_matrix[keep_positions]
            filtered_ids = [new_chunk_ids[pos] for pos in keep_positions]
            index.add(filtered_matrix)
            updated_ids = existing_ids + filtered_ids
        else:
            index = faiss.IndexFlatIP(new_dimension)
            index.add(new_matrix)
            filtered_ids = new_chunk_ids
            updated_ids = list(new_chunk_ids)

        _save_index_and_mapping(
            index_path,
            mapping_path,
            index,
            updated_ids,
            model_name,
        )

    return IndexBuildResult(
        chunks_indexed=len(filtered_ids),
        dimension=new_dimension,
        index_path=index_path,
        mapping_path=mapping_path,
    )


def remove_chunks_from_index(chunk_ids_to_remove: set[int]) -> int:
    """
    Remove vectors for `chunk_ids_to_remove` from the saved FAISS index and mapping.

    Uses IndexFlatIP.reconstruct() so remaining vectors are preserved without
    re-calling Ollama. Removes index files entirely if no vectors remain.
    Returns the number of vectors removed.
    """
    if not chunk_ids_to_remove:
        return 0

    index_path, mapping_path = get_index_paths()
    with _INDEX_LOCK:
        if not index_path.exists() or not mapping_path.exists():
            return 0

        index = faiss.read_index(str(index_path))
        mapping_data = _read_mapping_data(mapping_path)
        existing_ids = mapping_data['chunk_ids']

        if index.ntotal == 0 or not existing_ids:
            index_path.unlink(missing_ok=True)
            mapping_path.unlink(missing_ok=True)
            return 0

        if len(existing_ids) != index.ntotal:
            raise VectorStoreError(
                'Vector index and chunk mapping are out of sync. '
                'Rebuild the index with `python manage.py build_vector_index`.'
            )

        kept_positions = [
            pos for pos, cid in enumerate(existing_ids) if cid not in chunk_ids_to_remove
        ]
        removed_count = len(existing_ids) - len(kept_positions)
        if removed_count == 0:
            return 0

        if not kept_positions:
            index_path.unlink(missing_ok=True)
            mapping_path.unlink(missing_ok=True)
            return removed_count

        kept_vectors = np.asarray(
            [index.reconstruct(pos) for pos in kept_positions],
            dtype=np.float32,
        )
        new_index = faiss.IndexFlatIP(index.d)
        new_index.add(kept_vectors)
        model_name = mapping_data.get(
            'model', getattr(settings, 'OLLAMA_EMBED_MODEL', 'nomic-embed-text')
        )
        _save_index_and_mapping(
            index_path,
            mapping_path,
            new_index,
            [existing_ids[pos] for pos in kept_positions],
            model_name,
        )
        return removed_count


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
    mapping_data = _read_mapping_data(mapping_path)
    chunk_ids = mapping_data['chunk_ids']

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
