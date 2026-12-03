"""Tests for RAG question answering, Ollama generation, and POST /api/chat/ask/."""

import shutil
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import requests
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from chat.services.llm import (
    LLMModelNotFoundError,
    LLMUnavailableError,
    generate_answer,
)
from chat.services.suggestions import (
    FALLBACK_QUESTIONS,
    PERMANENT_SUGGESTION,
    clear_suggestions_cache,
)
from documents.models import Document, DocumentChunk
from documents.services.vector_store import EmptyVectorIndexError, SearchResult


def _build_dummy_pdf(text: str = 'Sample text') -> bytes:
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    return pdf_bytes


class LLMServiceTests(TestCase):
    """Unit tests for Ollama `/api/generate` client using mocked HTTP responses."""

    @patch('chat.services.llm.requests.post')
    def test_generate_answer_calls_non_streaming_ollama_generate(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            'model': 'qwen3:1.7b',
            'response': '<think>internal reasoning</think>\nRAG combines retrieval with generation.',
        }
        mock_post.return_value = mock_resp

        answer, model = generate_answer(
            prompt='Question: What is RAG?',
            system_prompt='Answer only from context.',
        )

        self.assertEqual(answer, 'RAG combines retrieval with generation.')
        self.assertEqual(model, 'qwen3:1.7b')
        called_url = mock_post.call_args.args[0]
        called_payload = mock_post.call_args.kwargs['json']
        self.assertTrue(called_url.endswith('/api/generate'))
        self.assertEqual(called_payload['model'], 'qwen3:1.7b')
        self.assertFalse(called_payload['stream'])
        self.assertEqual(called_payload['system'], 'Answer only from context.')

    def test_generate_answer_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            generate_answer('   ')

    @patch(
        'chat.services.llm.requests.post',
        side_effect=requests.ConnectionError('Connection refused'),
    )
    def test_missing_ollama_raises_llm_unavailable_error(self, _mock_post):
        with self.assertRaises(LLMUnavailableError) as ctx:
            generate_answer('What is AI?')
        self.assertIn('Ollama', str(ctx.exception))

    @patch('chat.services.llm.requests.post')
    def test_missing_qwen_model_raises_llm_model_not_found_error(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.json.return_value = {'error': "model 'qwen3:1.7b' not found"}
        mock_post.return_value = mock_resp

        with self.assertRaises(LLMModelNotFoundError) as ctx:
            generate_answer('What is AI?')
        self.assertIn('qwen3:1.7b', str(ctx.exception))
        self.assertIn('ollama pull', str(ctx.exception))


class AskQuestionAPITests(APITestCase):
    """Test suite for POST /api/chat/ask/ using mocked retrieval and Ollama services."""

    def setUp(self):
        self.ask_url = reverse('chat:chat-ask')
        self.temp_media_dir = tempfile.mkdtemp()
        self.temp_vectorstore_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)
        shutil.rmtree(self.temp_vectorstore_dir, ignore_errors=True)

    @patch('chat.services.llm.requests.post')
    @patch('chat.services.rag.search_similar_chunks')
    def test_ask_returns_grounded_answer_and_source_references(
        self,
        mock_search,
        mock_post,
    ):
        mock_search.return_value = [
            SearchResult(
                chunk_id=12,
                document_id=3,
                document_title='RAG Architecture Guide',
                page_number=2,
                chunk_index=1,
                score=0.8712,
                text='RAG retrieves relevant document chunks from FAISS before answering.',
            )
        ]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            'model': 'qwen3:1.7b',
            'response': 'RAG retrieves relevant chunks from FAISS before generating an answer.',
        }
        mock_post.return_value = mock_resp

        response = self.client.post(
            self.ask_url,
            {'question': 'How does RAG work?'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['model'], 'qwen3:1.7b')
        self.assertIn('FAISS', response.data['answer'])
        self.assertEqual(response.data['sources_count'], 1)
        source = response.data['sources'][0]
        self.assertEqual(source['document_title'], 'RAG Architecture Guide')
        self.assertEqual(source['page_number'], 2)
        self.assertEqual(source['chunk_id'], 12)

        # Ensure prompt sent to Ollama enforces context-only answering.
        sent_payload = mock_post.call_args.kwargs['json']
        self.assertIn('ONLY the provided context', sent_payload['system'])
        self.assertIn('does not provide enough information', sent_payload['system'])
        self.assertIn('RAG retrieves relevant document chunks from FAISS', sent_payload['prompt'])

    def test_ask_with_document_id_filters_faiss_results(self):
        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            doc_one = Document.objects.create(
                title='Doc One',
                file=SimpleUploadedFile('one.pdf', _build_dummy_pdf(), content_type='application/pdf'),
                status=Document.ProcessingStatus.COMPLETED,
                page_count=1,
            )
            doc_two = Document.objects.create(
                title='Doc Two',
                file=SimpleUploadedFile('two.pdf', _build_dummy_pdf(), content_type='application/pdf'),
                status=Document.ProcessingStatus.COMPLETED,
                page_count=1,
            )

        DocumentChunk.objects.create(
            document=doc_one,
            chunk_index=0,
            page_number=1,
            text='Doc One explains local FAISS vector search.',
        )
        DocumentChunk.objects.create(
            document=doc_two,
            chunk_index=0,
            page_number=1,
            text='Doc Two explains MySQL schema design.',
        )

        def fake_ollama_router(url, json=None, timeout=60):
            resp = MagicMock()
            resp.status_code = 200
            if url.endswith('/api/embed'):
                inputs = (json or {}).get('input', [])
                vectors = []
                for item in inputs:
                    if 'mysql' in item.lower() or 'doc two' in item.lower():
                        vectors.append([1.0, 0.2, 0.0])
                    else:
                        vectors.append([0.2, 1.0, 0.0])
                resp.json.return_value = {'model': 'nomic-embed-text', 'embeddings': vectors}
            else:
                resp.json.return_value = {
                    'model': 'qwen3:1.7b',
                    'response': 'Doc One explains local FAISS vector search.',
                }
            return resp

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', side_effect=fake_ollama_router),
            patch('chat.services.llm.requests.post', side_effect=fake_ollama_router),
        ):
            call_command('build_vector_index', stdout=StringIO())
            response = self.client.post(
                self.ask_url,
                {'question': 'What is in Doc Two or MySQL?', 'document_id': doc_one.id},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['sources_count'], 1)
        self.assertEqual(response.data['sources'][0]['document_id'], doc_one.id)
        self.assertEqual(response.data['sources'][0]['document_title'], 'Doc One')

    def test_ask_rejects_empty_question(self):
        response = self.client.post(
            self.ask_url,
            {'question': '   '},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('errors', response.data)

    def test_ask_returns_404_when_document_id_does_not_exist(self):
        response = self.client.post(
            self.ask_url,
            {'question': 'What does it say?', 'document_id': 99999},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn('not found', response.data['error'].lower())

    @patch(
        'chat.services.rag.search_similar_chunks',
        side_effect=EmptyVectorIndexError('No vector index found.'),
    )
    def test_ask_handles_missing_index(self, _mock_search):
        response = self.client.post(
            self.ask_url,
            {'question': 'What is RAG?'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn('No vector index found', response.data['error'])

    @patch('chat.services.rag.search_similar_chunks', return_value=[])
    def test_ask_handles_no_relevant_context(self, _mock_search):
        response = self.client.post(
            self.ask_url,
            {'question': 'What is the weather on Mars?'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn('No relevant context', response.data['error'])

    @patch(
        'chat.services.llm.requests.post',
        side_effect=requests.ConnectionError('Connection refused'),
    )
    @patch('chat.services.rag.search_similar_chunks')
    def test_ask_handles_ollama_unavailable(self, mock_search, _mock_post):
        mock_search.return_value = [
            SearchResult(
                chunk_id=1,
                document_id=1,
                document_title='Doc',
                page_number=1,
                chunk_index=0,
                score=0.9,
                text='Sample context.',
            )
        ]
        response = self.client.post(
            self.ask_url,
            {'question': 'What is this?'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertIn('Could not connect to Ollama', response.data['error'])

    @patch('chat.services.llm.requests.post')
    @patch('chat.services.rag.search_similar_chunks')
    def test_ask_handles_missing_llm_model(self, mock_search, mock_post):
        mock_search.return_value = [
            SearchResult(
                chunk_id=1,
                document_id=1,
                document_title='Doc',
                page_number=1,
                chunk_index=0,
                score=0.9,
                text='Sample context.',
            )
        ]
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.json.return_value = {'error': "model 'qwen3:1.7b' not found"}
        mock_post.return_value = mock_resp

        response = self.client.post(
            self.ask_url,
            {'question': 'What is this?'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertIn('qwen3:1.7b', response.data['error'])


class SuggestedQuestionsAPITests(APITestCase):
    """Test suite for GET /api/chat/suggestions/ using mocked Ollama responses."""

    def setUp(self):
        clear_suggestions_cache()
        self.suggestions_url = reverse('chat:chat-suggestions')
        self.temp_media_dir = tempfile.mkdtemp()

    def tearDown(self):
        clear_suggestions_cache()
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)

    def _create_document(self, title: str, extracted_text: str, doc_status: str = Document.ProcessingStatus.COMPLETED) -> Document:
        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            return Document.objects.create(
                title=title,
                file=SimpleUploadedFile('sample.pdf', _build_dummy_pdf(), content_type='application/pdf'),
                status=doc_status,
                page_count=2,
                extracted_text=extracted_text,
            )

    @patch('chat.services.llm.requests.post')
    def test_generates_document_specific_questions_and_keeps_summary_chip(self, mock_post):
        doc = self._create_document(
            'MySQL Guide',
            'In MySQL, B-Tree indexes speed up WHERE filters and JOIN operations. '
            'Docker multi-stage builds keep production container images compact.',
        )
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            'model': 'qwen3:1.7b',
            'response': '["How do B-Tree indexes speed up MySQL queries?", "Why use Docker multi-stage builds?"]',
        }
        mock_post.return_value = mock_resp

        response = self.client.get(f'{self.suggestions_url}?document_id={doc.id}')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['document_id'], doc.id)
        self.assertFalse(response.data['used_fallback'])
        self.assertEqual(
            response.data['suggestions'],
            [
                'How do B-Tree indexes speed up MySQL queries?',
                'Why use Docker multi-stage builds?',
                PERMANENT_SUGGESTION,
            ],
        )

        # Second call for the same document should reuse cache without another Ollama call.
        cached_response = self.client.get(f'{self.suggestions_url}?document_id={doc.id}')
        self.assertEqual(cached_response.status_code, status.HTTP_200_OK)
        self.assertEqual(cached_response.data['suggestions'], response.data['suggestions'])
        mock_post.assert_called_once()

    def test_insufficient_text_returns_fallback_questions_with_summary(self):
        doc = self._create_document('Tiny PDF', 'Too short.')

        response = self.client.get(f'{self.suggestions_url}?document_id={doc.id}')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['used_fallback'])
        self.assertEqual(
            response.data['suggestions'],
            [FALLBACK_QUESTIONS[0], FALLBACK_QUESTIONS[1], PERMANENT_SUGGESTION],
        )

    @patch(
        'chat.services.llm.requests.post',
        side_effect=requests.ConnectionError('Connection refused'),
    )
    def test_ollama_failure_falls_back_cleanly(self, _mock_post):
        doc = self._create_document(
            'AI Guide',
            'Retrieval-Augmented Generation combines dense FAISS vector search with local LLMs '
            'to answer questions accurately from private PDF files.',
        )

        response = self.client.get(f'{self.suggestions_url}?document_id={doc.id}')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['used_fallback'])
        self.assertEqual(response.data['suggestions'][-1], PERMANENT_SUGGESTION)
        self.assertEqual(len(response.data['suggestions']), 3)

    def test_all_documents_mode_without_documents_returns_fallback(self):
        response = self.client.get(self.suggestions_url)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIsNone(response.data['document_id'])
        self.assertTrue(response.data['used_fallback'])
        self.assertEqual(response.data['suggestions'][-1], PERMANENT_SUGGESTION)

    def test_invalid_or_missing_document_id_returns_error(self):
        bad_res = self.client.get(f'{self.suggestions_url}?document_id=abc')
        self.assertEqual(bad_res.status_code, status.HTTP_400_BAD_REQUEST)

        missing_res = self.client.get(f'{self.suggestions_url}?document_id=99999')
        self.assertEqual(missing_res.status_code, status.HTTP_404_NOT_FOUND)
