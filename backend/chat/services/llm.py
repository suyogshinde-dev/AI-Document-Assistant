"""Client service for generating answers via local Ollama `/api/generate`."""

import re

import requests
from django.conf import settings

from documents.services.embeddings import extract_ollama_error_message

THINK_TAG_PATTERN = re.compile(r'<think>.*?</think>', flags=re.DOTALL | re.IGNORECASE)


class LLMServiceError(Exception):
    """Base error raised when LLM answer generation fails."""


class LLMUnavailableError(LLMServiceError):
    """Raised when the local Ollama server cannot be reached."""


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured Ollama LLM model is not installed locally."""


def _clean_model_response(raw_text: str) -> str:
    """Remove any Qwen thinking tags if present and trim surrounding whitespace."""
    cleaned = THINK_TAG_PATTERN.sub('', raw_text or '')
    return cleaned.strip()


def generate_answer(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 120,
) -> tuple[str, str]:
    """
    Send a non-streaming prompt to Ollama's `/api/generate` endpoint.

    Returns `(answer_text, model_name)`.
    """
    cleaned_prompt = (prompt or '').strip()
    if not cleaned_prompt:
        raise ValueError('Prompt cannot be empty.')

    target_model = model or getattr(settings, 'OLLAMA_LLM_MODEL', 'qwen3:1.7b')
    target_base_url = (
        base_url or getattr(settings, 'OLLAMA_BASE_URL', 'http://localhost:11434')
    ).rstrip('/')
    endpoint = f'{target_base_url}/api/generate'

    payload: dict = {
        'model': target_model,
        'prompt': cleaned_prompt,
        'stream': False,
        'think': False,
        'options': {
            'temperature': 0.1,
        },
    }
    if system_prompt:
        payload['system'] = system_prompt

    try:
        response = requests.post(endpoint, json=payload, timeout=timeout)
    except (requests.ConnectionError, requests.Timeout) as exc:
        raise LLMUnavailableError(
            f'Could not connect to Ollama at {target_base_url}. '
            'Make sure Ollama is installed and running.'
        ) from exc
    except requests.RequestException as exc:
        raise LLMServiceError(f'Ollama generation request failed: {exc}') from exc

    if response.status_code != 200:
        error_detail = extract_ollama_error_message(response)
        lowered = error_detail.lower()
        if response.status_code == 404 or 'not found' in lowered or 'pull' in lowered:
            raise LLMModelNotFoundError(
                f"LLM model '{target_model}' was not found in Ollama ({error_detail}). "
                f'Run `ollama pull {target_model}` first.'
            )
        raise LLMServiceError(
            f'Ollama generation request failed (status {response.status_code}): {error_detail}'
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise LLMServiceError('Ollama returned invalid JSON response.') from exc

    answer = _clean_model_response(data.get('response', ''))
    if not answer:
        raise LLMServiceError('Ollama returned an empty answer.')

    return answer, str(data.get('model') or target_model)
