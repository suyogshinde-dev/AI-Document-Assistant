"""Generate document-specific suggested questions using local Ollama (`qwen3:1.7b`)."""

import json
import re

from chat.services.llm import LLMServiceError, generate_answer
from documents.models import Document

PERMANENT_SUGGESTION = 'Summarize this document'
FALLBACK_QUESTIONS = (
    'What are the main topics covered in this document?',
    'What key concepts or terms are explained here?',
)

MIN_TEXT_LENGTH = 80
MAX_CONTEXT_CHARS = 2500
MAX_QUESTION_LENGTH = 100
TARGET_DYNAMIC_COUNT = 2

# Cache generated suggestions by `(cache_key, text_length)` to keep document switching fast.
_SUGGESTIONS_CACHE: dict[tuple[str, int], list[str]] = {}

SUGGESTION_SYSTEM_PROMPT = (
    'You generate concise study questions from document excerpts. '
    'Return ONLY a JSON array of exactly 2 short, clear questions that can be '
    'answered directly from the provided text. Each question must be under 90 characters '
    'and must not ask to summarize the whole document.'
)


def clear_suggestions_cache() -> None:
    """Clear the in-memory suggestions cache (useful for tests)."""
    _SUGGESTIONS_CACHE.clear()


def invalidate_document_suggestions(document_id: int) -> None:
    """Remove cached suggestions for a deleted document and All-Documents queries."""
    doc_prefix = f'doc:{document_id}'
    stale_keys = [
        key
        for key in _SUGGESTIONS_CACHE
        if key[0] == doc_prefix or key[0].startswith('all:')
    ]
    for key in stale_keys:
        _SUGGESTIONS_CACHE.pop(key, None)


def _clean_question_line(raw_line: str) -> str:
    """Strip numbering, bullets, and surrounding quotes from a candidate question."""
    cleaned = raw_line.strip()
    cleaned = re.sub(r'^(?:\d+[.)]|[-*•])\s*', '', cleaned)
    cleaned = cleaned.strip('"\'` ')
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned


def _parse_generated_questions(raw_output: str) -> list[str]:
    """Parse up to 2 concise, non-duplicate questions from Ollama output."""
    candidates: list[str] = []
    text = (raw_output or '').strip()

    # Strip optional markdown code fences if the model wraps JSON.
    fenced_match = re.search(r'```(?:json)?\s*(.*?)```', text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        text = fenced_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            candidates = [str(item) for item in parsed]
    except ValueError:
        candidates = text.splitlines()

    results: list[str] = []
    seen_lower: set[str] = {PERMANENT_SUGGESTION.lower()}

    for candidate in candidates:
        cleaned = _clean_question_line(candidate)
        if not cleaned or len(cleaned) < 12 or len(cleaned) > MAX_QUESTION_LENGTH:
            continue
        if 'summarize' in cleaned.lower():
            continue
        if not cleaned.endswith('?'):
            cleaned = f'{cleaned.rstrip(".!")}?'
        lowered = cleaned.lower()
        if lowered in seen_lower:
            continue
        seen_lower.add(lowered)
        results.append(cleaned)
        if len(results) >= TARGET_DYNAMIC_COUNT:
            break

    return results


def _build_suggestions_response(dynamic_questions: list[str]) -> list[str]:
    """Ensure exactly 2 specific/fallback questions plus the permanent summary chip."""
    combined = list(dynamic_questions[:TARGET_DYNAMIC_COUNT])
    for fallback in FALLBACK_QUESTIONS:
        if len(combined) >= TARGET_DYNAMIC_COUNT:
            break
        if fallback.lower() not in {q.lower() for q in combined}:
            combined.append(fallback)
    combined.append(PERMANENT_SUGGESTION)
    return combined


def _collect_context_for_all_documents() -> tuple[str, str]:
    """Combine short excerpts from recent completed documents for All-Documents mode."""
    recent_docs = list(
        Document.objects.filter(status=Document.ProcessingStatus.COMPLETED)
        .exclude(extracted_text='')
        .order_by('-uploaded_at')[:3]
    )
    if not recent_docs:
        return '', 'all:0'

    per_doc_limit = MAX_CONTEXT_CHARS // len(recent_docs)
    excerpts = []
    cache_parts = []
    for doc in recent_docs:
        snippet = doc.extracted_text.strip()[:per_doc_limit]
        if snippet:
            excerpts.append(f'[{doc.title}]\n{snippet}')
            cache_parts.append(f'{doc.id}:{len(doc.extracted_text)}')

    return '\n\n'.join(excerpts), 'all:' + ','.join(cache_parts)


def generate_suggested_questions(
    document: Document | None = None,
) -> tuple[list[str], bool]:
    """
    Generate 2 document-specific questions plus the permanent 'Summarize this document' chip.

    Returns `(suggestions, used_fallback)`.
    """
    if document is not None:
        if document.status != Document.ProcessingStatus.COMPLETED:
            return _build_suggestions_response([]), True
        context_text = (document.extracted_text or '').strip()[:MAX_CONTEXT_CHARS]
        cache_key = (f'doc:{document.id}', len(document.extracted_text or ''))
        title_hint = document.title or 'Uploaded Document'
    else:
        context_text, key_tag = _collect_context_for_all_documents()
        cache_key = (key_tag, len(context_text))
        title_hint = 'Uploaded Documents'

    if len(context_text) < MIN_TEXT_LENGTH:
        return _build_suggestions_response([]), True

    cached = _SUGGESTIONS_CACHE.get(cache_key)
    if cached is not None:
        return list(cached), False

    prompt = (
        f'Document title: {title_hint}\n\n'
        f'Document excerpt:\n{context_text}\n\n'
        'Generate 2 concise, specific questions answerable from this excerpt as a JSON array:'
    )

    try:
        raw_response, _model = generate_answer(
            prompt=prompt,
            system_prompt=SUGGESTION_SYSTEM_PROMPT,
            timeout=60,
        )
    except (LLMServiceError, ValueError):
        return _build_suggestions_response([]), True

    parsed_questions = _parse_generated_questions(raw_response)
    if len(parsed_questions) < TARGET_DYNAMIC_COUNT:
        return _build_suggestions_response(parsed_questions), True

    final_suggestions = _build_suggestions_response(parsed_questions)
    _SUGGESTIONS_CACHE[cache_key] = list(final_suggestions)
    return final_suggestions, False
