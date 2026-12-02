"""Retrieval-Augmented Generation (RAG) orchestration service."""

from dataclasses import dataclass

from chat.services.llm import generate_answer
from documents.models import Document
from documents.services.vector_store import SearchResult, search_similar_chunks

DEFAULT_RAG_TOP_K = 4
DEFAULT_MIN_SIMILARITY_SCORE = 0.15

RAG_SYSTEM_PROMPT = (
    'You are a helpful AI Document Assistant. '
    'Answer the user question using ONLY the provided context excerpts below. '
    'Do not use outside knowledge or invent facts. '
    'If the provided context does not contain enough information to answer the question, '
    'reply clearly: "The document does not provide enough information to answer this question."'
)


class RAGError(Exception):
    """Base error for RAG question answering."""


class DocumentNotFoundError(RAGError):
    """Raised when an optional `document_id` does not exist in the database."""


class NoRelevantContextError(RAGError):
    """Raised when FAISS retrieval finds no relevant chunks for the question."""


@dataclass(frozen=True)
class RAGAnswer:
    """Structured RAG response with generated answer and supporting chunk sources."""

    question: str
    answer: str
    model: str
    sources: list[SearchResult]


def build_rag_prompt(question: str, sources: list[SearchResult]) -> tuple[str, str]:
    """Format retrieved chunks and user question into `(system_prompt, prompt)`."""
    context_blocks = []
    for index, source in enumerate(sources, start=1):
        context_blocks.append(
            f'[Source {index} | Document: {source.document_title} | '
            f'Page: {source.page_number} | Chunk ID: {source.chunk_id}]\n'
            f'{source.text}'
        )

    formatted_context = '\n\n'.join(context_blocks)
    user_prompt = (
        f'Context:\n{formatted_context}\n\n'
        f'Question: {question}\n\n'
        'Answer based only on the context above:'
    )
    return RAG_SYSTEM_PROMPT, user_prompt


def answer_question(
    question: str,
    document_id: int | None = None,
    top_k: int = DEFAULT_RAG_TOP_K,
    min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
) -> RAGAnswer:
    """
    Retrieve relevant document chunks from FAISS and generate a grounded answer via Ollama.
    """
    cleaned_question = (question or '').strip()
    if not cleaned_question:
        raise ValueError('Question cannot be empty.')

    if document_id is not None and not Document.objects.filter(id=document_id).exists():
        raise DocumentNotFoundError(f'Document with id {document_id} was not found.')

    sources = search_similar_chunks(
        query=cleaned_question,
        top_k=top_k,
        document_id=document_id,
        min_score=min_score,
    )

    if not sources:
        if document_id is not None:
            raise NoRelevantContextError(
                f'No relevant context was found for document id {document_id}. '
                'Make sure the document has been indexed with `build_vector_index`.'
            )
        raise NoRelevantContextError(
            'No relevant context was found in the indexed documents for this question.'
        )

    system_prompt, prompt = build_rag_prompt(cleaned_question, sources)
    answer_text, model_name = generate_answer(
        prompt=prompt,
        system_prompt=system_prompt,
    )

    return RAGAnswer(
        question=cleaned_question,
        answer=answer_text,
        model=model_name,
        sources=sources,
    )
