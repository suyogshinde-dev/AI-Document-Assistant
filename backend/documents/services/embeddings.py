"""Client service for generating text embeddings via local Ollama."""

import requests
from django.conf import settings


class EmbeddingServiceError(Exception):
    """Base error raised when embedding generation fails."""


class OllamaUnavailableError(EmbeddingServiceError):
    """Raised when the local Ollama server cannot be reached."""


class EmbeddingModelNotFoundError(EmbeddingServiceError):
    """Raised when the requested Ollama embedding model is not installed locally."""


def extract_ollama_error_message(response: requests.Response) -> str:
    """Parse an error message from an Ollama JSON response if available."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get('error'):
            return str(payload['error'])
    except ValueError:
        pass
    return response.text.strip() or f'HTTP {response.status_code}'


def generate_embeddings(
    texts: list[str],
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 60,
) -> list[list[float]]:
    """
    Generate embedding vectors for a list of texts using Ollama's `/api/embed` endpoint.

    Compatible with Ollama 0.2+ (including 0.40.19).
    """
    if not texts:
        return []

    cleaned_texts = [text.strip() for text in texts]
    if any(not item for item in cleaned_texts):
        raise ValueError('Cannot generate embeddings for empty text.')

    target_model = model or getattr(settings, 'OLLAMA_EMBED_MODEL', 'nomic-embed-text')
    target_base_url = (
        base_url or getattr(settings, 'OLLAMA_BASE_URL', 'http://localhost:11434')
    ).rstrip('/')
    endpoint = f'{target_base_url}/api/embed'

    try:
        response = requests.post(
            endpoint,
            json={'model': target_model, 'input': cleaned_texts},
            timeout=timeout,
        )
    except (requests.ConnectionError, requests.Timeout) as exc:
        raise OllamaUnavailableError(
            f'Could not connect to Ollama at {target_base_url}. '
            'Make sure Ollama is installed and running.'
        ) from exc
    except requests.RequestException as exc:
        raise EmbeddingServiceError(f'Ollama request failed: {exc}') from exc

    if response.status_code != 200:
        error_detail = extract_ollama_error_message(response)
        lowered = error_detail.lower()
        if response.status_code == 404 or 'not found' in lowered or 'pull' in lowered:
            raise EmbeddingModelNotFoundError(
                f"Embedding model '{target_model}' was not found in Ollama ({error_detail}). "
                f'Run `ollama pull {target_model}` first.'
            )
        raise EmbeddingServiceError(
            f'Ollama embedding request failed (status {response.status_code}): {error_detail}'
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise EmbeddingServiceError('Ollama returned invalid JSON response.') from exc

    embeddings = payload.get('embeddings')
    if not isinstance(embeddings, list) or len(embeddings) != len(cleaned_texts):
        raise EmbeddingServiceError(
            'Ollama response did not include the expected number of embeddings.'
        )

    return embeddings


def generate_embedding(
    text: str,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 60,
) -> list[float]:
    """Generate a single embedding vector for one non-empty string."""
    if not text or not text.strip():
        raise ValueError('Query or chunk text cannot be empty.')
    vectors = generate_embeddings(
        [text],
        model=model,
        base_url=base_url,
        timeout=timeout,
    )
    return vectors[0]
