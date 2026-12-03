"""Tests for PDF upload, text extraction, chunking, embeddings, and FAISS search."""

import json
import shutil
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import requests
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from documents.models import Document, DocumentChunk
from documents.services.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    save_document_chunks,
    split_text_into_chunks,
)
from documents.services.embeddings import (
    EmbeddingModelNotFoundError,
    OllamaUnavailableError,
    generate_embedding,
    generate_embeddings,
)
from documents.services.pdf_extractor import PageText
from documents.services.vector_store import (
    INDEX_FILENAME,
    MAPPING_FILENAME,
    EmptyVectorIndexError,
    add_chunks_to_index,
    search_similar_chunks,
)
from documents.validators import MAX_PDF_SIZE_BYTES


def build_pdf_bytes(pages_text: list[str] | None = None) -> bytes:
    """Generate a PDF in memory with one page per entry in `pages_text`."""
    pdf_doc = pymupdf.open()
    entries = pages_text if pages_text is not None else ['']
    for text in entries:
        page = pdf_doc.new_page(width=612, height=792)
        if text:
            rect = pymupdf.Rect(54, 54, 558, 738)
            page.insert_textbox(rect, text, fontsize=11, fontname='helv')
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    return pdf_bytes


def _fake_topic_vector(text: str) -> list[float]:
    """Return a deterministic 4D vector for mocked Ollama embedding tests."""
    lowered = text.lower()
    if 'rag' in lowered or 'retrieval' in lowered or 'faiss' in lowered:
        return [1.0, 0.1, 0.0, 0.0]
    if 'machine learning' in lowered or 'supervised' in lowered:
        return [0.0, 1.0, 0.1, 0.0]
    if 'natural language' in lowered or 'nlp' in lowered:
        return [0.0, 0.1, 1.0, 0.0]
    return [0.0, 0.0, 0.1, 1.0]


def _mock_ollama_embed_response(url, json=None, timeout=60):
    """Simulate Ollama `/api/embed` HTTP 200 responses without network calls."""
    inputs = (json or {}).get('input', [])
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        'model': (json or {}).get('model', 'nomic-embed-text'),
        'embeddings': [_fake_topic_vector(item) for item in inputs],
    }
    return response


class TextChunkingServiceTests(TestCase):
    """Unit tests for text chunking, overlap, page numbers, empty text, and storage."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)

    def test_split_empty_or_whitespace_text_returns_no_chunks(self):
        self.assertEqual(split_text_into_chunks(''), [])
        self.assertEqual(split_text_into_chunks('   \n\t  '), [])
        self.assertEqual(chunk_pages([]), [])

    def test_split_long_text_creates_expected_chunk_sizes_and_overlap(self):
        # Build ~2,100 characters of distinct, predictable words so overlap is verifiable.
        words = [f'word{i:04d}' for i in range(240)]
        long_text = ' '.join(words)

        chunks = split_text_into_chunks(
            long_text,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )

        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks[:-1]:
            self.assertLessEqual(len(chunk), DEFAULT_CHUNK_SIZE)
            self.assertGreaterEqual(len(chunk), DEFAULT_CHUNK_SIZE - 150)

        # Verify consecutive chunks share overlapping content (~120 chars).
        for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
            prev_tail_words = prev_chunk[-DEFAULT_CHUNK_OVERLAP:].split()
            shared_words = [w for w in prev_tail_words if w in next_chunk[:DEFAULT_CHUNK_OVERLAP + 30]]
            self.assertTrue(
                len(shared_words) >= 5,
                f'Expected overlap between consecutive chunks, got shared={shared_words}',
            )

    def test_chunk_pages_preserves_page_numbers_and_sequential_indices(self):
        page1_text = ' '.join(f'p1w{i:04d}' for i in range(150))  # ~1,350 chars -> 2 chunks
        page2_text = 'Short content on page two.'
        pages = [
            PageText(page_number=1, text=page1_text),
            PageText(page_number=2, text=page2_text),
        ]

        chunks = chunk_pages(pages)

        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])
        self.assertEqual([c.page_number for c in chunks], [1, 1, 2])
        self.assertEqual(chunks[-1].text, page2_text)

    def test_save_document_chunks_avoids_duplicates_and_cascades_on_delete(self):
        pdf_bytes = build_pdf_bytes(['Page one text.', 'Page two text.'])
        uploaded = SimpleUploadedFile('sample.pdf', pdf_bytes, content_type='application/pdf')

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            document = Document.objects.create(
                title='Reprocess Test',
                file=uploaded,
                status=Document.ProcessingStatus.COMPLETED,
            )

        pages = [
            PageText(page_number=1, text='Page one text.'),
            PageText(page_number=2, text='Page two text.'),
        ]

        save_document_chunks(document, pages)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 2)

        # Processing the same document again must replace chunks rather than duplicating them.
        save_document_chunks(document, pages)
        saved_chunks = list(DocumentChunk.objects.filter(document=document).order_by('chunk_index'))
        self.assertEqual(len(saved_chunks), 2)
        self.assertEqual([c.chunk_index for c in saved_chunks], [0, 1])
        self.assertEqual([c.page_number for c in saved_chunks], [1, 2])

        # Deleting the parent Document should cascade and remove all associated chunks.
        document_id = document.id
        document.delete()
        self.assertEqual(DocumentChunk.objects.filter(document_id=document_id).count(), 0)


class DocumentUploadAPITests(APITestCase):
    """Test suite for POST /api/documents/upload/."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()
        self.temp_vectorstore_dir = tempfile.mkdtemp()
        self.upload_url = reverse('documents:document-upload')

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)
        shutil.rmtree(self.temp_vectorstore_dir, ignore_errors=True)

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_upload_valid_multipage_pdf_extracts_and_stores_chunks(self, _mock_post):
        long_page_one = ' '.join(f'alpha{i:04d}' for i in range(130))  # > 800 chars -> 2 chunks
        page_two = 'Second page summary text for RAG.'
        pdf_bytes = build_pdf_bytes([long_page_one, page_two])
        uploaded = SimpleUploadedFile(
            'sample_notes.pdf',
            pdf_bytes,
            content_type='application/pdf',
        )

        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            response = self.client.post(
                self.upload_url,
                {'title': 'Sample Notes', 'file': uploaded},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['indexed_chunks'], 3)
        self.assertEqual(response.data['document']['status'], Document.ProcessingStatus.COMPLETED)
        self.assertEqual(response.data['document']['page_count'], 2)
        self.assertEqual(response.data['document']['chunk_count'], 3)

        document = Document.objects.get(id=response.data['document']['id'])
        self.assertEqual(document.title, 'Sample Notes')
        self.assertIn('alpha0000', document.extracted_text)

        chunks = list(document.chunks.order_by('chunk_index'))
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])
        self.assertEqual([c.page_number for c in chunks], [1, 1, 2])
        self.assertIn('Second page summary text for RAG.', chunks[2].text)

        # First upload should automatically create the FAISS index and mapping.
        index_path = Path(self.temp_vectorstore_dir) / INDEX_FILENAME
        mapping_path = Path(self.temp_vectorstore_dir) / MAPPING_FILENAME
        self.assertTrue(index_path.exists())
        self.assertTrue(mapping_path.exists())

        mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
        self.assertEqual(mapping['chunk_ids'], [c.id for c in chunks])

        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            hits = search_similar_chunks('RAG summary', top_k=3)
        self.assertEqual(len(hits), 3)

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_incremental_second_upload_preserves_existing_vectors(self, _mock_post):
        first_pdf = SimpleUploadedFile(
            'ml_notes.pdf',
            build_pdf_bytes(['Machine learning uses supervised learning algorithms.']),
            content_type='application/pdf',
        )
        second_pdf = SimpleUploadedFile(
            'rag_notes.pdf',
            build_pdf_bytes(['Retrieval-Augmented Generation retrieves context via FAISS.']),
            content_type='application/pdf',
        )

        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            res_one = self.client.post(
                self.upload_url,
                {'title': 'ML Notes', 'file': first_pdf},
                format='multipart',
            )
            res_two = self.client.post(
                self.upload_url,
                {'title': 'RAG Notes', 'file': second_pdf},
                format='multipart',
            )

        self.assertEqual(res_one.status_code, status.HTTP_201_CREATED)
        self.assertEqual(res_two.status_code, status.HTTP_201_CREATED)

        doc_one_id = res_one.data['document']['id']
        doc_two_id = res_two.data['document']['id']
        expected_ids = list(
            DocumentChunk.objects.filter(document_id__in=[doc_one_id, doc_two_id])
            .order_by('id')
            .values_list('id', flat=True)
        )

        mapping = json.loads(
            (Path(self.temp_vectorstore_dir) / MAPPING_FILENAME).read_text(encoding='utf-8')
        )
        self.assertEqual(mapping['chunk_ids'], expected_ids)

        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            rag_hits = search_similar_chunks('FAISS retrieval', top_k=2, document_id=doc_two_id)
            ml_hits = search_similar_chunks('supervised learning', top_k=2, document_id=doc_one_id)

        self.assertEqual(len(rag_hits), 1)
        self.assertEqual(rag_hits[0].document_id, doc_two_id)
        self.assertEqual(len(ml_hits), 1)
        self.assertEqual(ml_hits[0].document_id, doc_one_id)

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_incremental_indexing_prevents_duplicate_vectors_on_retry(self, mock_post):
        pdf_file = SimpleUploadedFile(
            'retry.pdf',
            build_pdf_bytes(['Retrieval-Augmented Generation with FAISS.']),
            content_type='application/pdf',
        )

        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            res = self.client.post(
                self.upload_url,
                {'title': 'Retry Doc', 'file': pdf_file},
                format='multipart',
            )
            self.assertEqual(res.status_code, status.HTTP_201_CREATED)
            chunks = list(DocumentChunk.objects.filter(document_id=res.data['document']['id']))

            # Retrying incremental indexing for the same chunks must add 0 duplicates.
            retry_result = add_chunks_to_index(chunks)

        self.assertEqual(retry_result.chunks_indexed, 0)
        self.assertEqual(mock_post.call_count, 1)

        mapping = json.loads(
            (Path(self.temp_vectorstore_dir) / MAPPING_FILENAME).read_text(encoding='utf-8')
        )
        self.assertEqual(mapping['chunk_ids'], [c.id for c in chunks])

    def test_upload_handles_embedding_failure_and_preserves_existing_index(self):
        first_pdf = SimpleUploadedFile(
            'first.pdf',
            build_pdf_bytes(['Machine learning fundamentals.']),
            content_type='application/pdf',
        )
        second_pdf = SimpleUploadedFile(
            'second.pdf',
            build_pdf_bytes(['Retrieval-Augmented Generation details.']),
            content_type='application/pdf',
        )

        with (
            override_settings(
                MEDIA_ROOT=self.temp_media_dir,
                VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
            ),
            patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response),
        ):
            first_res = self.client.post(
                self.upload_url,
                {'title': 'First Doc', 'file': first_pdf},
                format='multipart',
            )
        self.assertEqual(first_res.status_code, status.HTTP_201_CREATED)

        mapping_path = Path(self.temp_vectorstore_dir) / MAPPING_FILENAME
        original_mapping = mapping_path.read_text(encoding='utf-8')

        with (
            override_settings(
                MEDIA_ROOT=self.temp_media_dir,
                VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
            ),
            patch(
                'documents.services.embeddings.requests.post',
                side_effect=requests.ConnectionError('Connection refused'),
            ),
        ):
            second_res = self.client.post(
                self.upload_url,
                {'title': 'Second Doc', 'file': second_pdf},
                format='multipart',
            )

        self.assertEqual(second_res.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertEqual(second_res.data['document']['status'], Document.ProcessingStatus.FAILED)
        self.assertIn('Could not connect to Ollama', second_res.data['error'])

        # Text and chunks are preserved in MySQL for recovery via build_vector_index.
        failed_doc = Document.objects.get(id=second_res.data['document']['id'])
        self.assertEqual(failed_doc.status, Document.ProcessingStatus.FAILED)
        self.assertEqual(failed_doc.chunks.count(), 1)

        # Existing FAISS index and mapping remain intact.
        self.assertEqual(mapping_path.read_text(encoding='utf-8'), original_mapping)

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_incremental_upload_and_delete_stay_consistent(self, _mock_post):
        doc_a_pdf = SimpleUploadedFile(
            'doc_a.pdf',
            build_pdf_bytes(['Retrieval-Augmented Generation with FAISS.']),
            content_type='application/pdf',
        )
        doc_b_pdf = SimpleUploadedFile(
            'doc_b.pdf',
            build_pdf_bytes(['Natural language processing and tokenization.']),
            content_type='application/pdf',
        )

        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            res_a = self.client.post(
                self.upload_url,
                {'title': 'Doc A', 'file': doc_a_pdf},
                format='multipart',
            )
            res_b = self.client.post(
                self.upload_url,
                {'title': 'Doc B', 'file': doc_b_pdf},
                format='multipart',
            )
            doc_a_id = res_a.data['document']['id']
            doc_b_id = res_b.data['document']['id']

            delete_url = reverse('documents:document-detail', kwargs={'document_id': doc_a_id})
            del_res = self.client.delete(delete_url)
            self.assertEqual(del_res.status_code, status.HTTP_200_OK)
            self.assertEqual(del_res.data['removed_vectors_count'], 1)

            remaining_hits = search_similar_chunks('Natural language processing', top_k=5)

        self.assertEqual(len(remaining_hits), 1)
        self.assertEqual(remaining_hits[0].document_id, doc_b_id)

    def test_upload_pdf_without_extractable_text_creates_no_chunks(self):
        blank_pdf_bytes = build_pdf_bytes([''])
        uploaded = SimpleUploadedFile(
            'scanned_blank.pdf',
            blank_pdf_bytes,
            content_type='application/pdf',
        )

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            response = self.client.post(
                self.upload_url,
                {'file': uploaded},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['document']['status'], Document.ProcessingStatus.NO_TEXT)
        self.assertEqual(response.data['document']['chunk_count'], 0)
        self.assertEqual(response.data['document']['title'], 'scanned_blank')
        self.assertTrue(response.data['document']['error_message'])

        document = Document.objects.get(id=response.data['document']['id'])
        self.assertEqual(document.extracted_text, '')
        self.assertEqual(document.chunks.count(), 0)

    def test_reject_non_pdf_file_extension(self):
        txt_file = SimpleUploadedFile(
            'notes.txt',
            b'Plain text content',
            content_type='text/plain',
        )

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            response = self.client.post(
                self.upload_url,
                {'file': txt_file},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(Document.objects.count(), 0)
        self.assertEqual(DocumentChunk.objects.count(), 0)

    def test_reject_fake_pdf_without_magic_header(self):
        fake_pdf = SimpleUploadedFile(
            'disguised.pdf',
            b'Not actually a PDF file',
            content_type='application/pdf',
        )

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            response = self.client.post(
                self.upload_url,
                {'file': fake_pdf},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(Document.objects.count(), 0)

    def test_reject_oversized_pdf(self):
        oversized_content = b'%PDF-1.4\n' + (b'0' * MAX_PDF_SIZE_BYTES)
        oversized_pdf = SimpleUploadedFile(
            'too_large.pdf',
            oversized_content,
            content_type='application/pdf',
        )

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            response = self.client.post(
                self.upload_url,
                {'file': oversized_pdf},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(Document.objects.count(), 0)

    def test_corrupt_pdf_marks_document_failed_and_creates_no_chunks(self):
        corrupt_pdf = SimpleUploadedFile(
            'corrupt.pdf',
            b'%PDF-1.4\ncorrupted-binary-content',
            content_type='application/pdf',
        )

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            response = self.client.post(
                self.upload_url,
                {'file': corrupt_pdf},
                format='multipart',
            )

        self.assertEqual(response.status_code, status.HTTP_422_UNPROCESSABLE_ENTITY)
        self.assertEqual(response.data['document']['status'], Document.ProcessingStatus.FAILED)
        self.assertEqual(response.data['document']['chunk_count'], 0)
        self.assertEqual(Document.objects.count(), 1)
        self.assertEqual(DocumentChunk.objects.count(), 0)


class EmbeddingServiceTests(TestCase):
    """Unit tests for the Ollama embedding client using mocked HTTP responses."""

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_generate_embeddings_calls_ollama_embed_endpoint(self, mock_post):
        vectors = generate_embeddings(['Hello RAG', 'Machine learning'])

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 4)
        mock_post.assert_called_once()
        called_url = mock_post.call_args.args[0]
        called_payload = mock_post.call_args.kwargs['json']
        self.assertTrue(called_url.endswith('/api/embed'))
        self.assertEqual(called_payload['model'], 'nomic-embed-text')
        self.assertEqual(called_payload['input'], ['Hello RAG', 'Machine learning'])

    def test_generate_embedding_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            generate_embedding('   ')

    @patch(
        'documents.services.embeddings.requests.post',
        side_effect=requests.ConnectionError('Connection refused'),
    )
    def test_missing_ollama_raises_clear_unavailable_error(self, _mock_post):
        with self.assertRaises(OllamaUnavailableError) as ctx:
            generate_embedding('What is RAG?')
        self.assertIn('Ollama', str(ctx.exception))

    @patch('documents.services.embeddings.requests.post')
    def test_missing_model_raises_clear_model_not_found_error(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.json.return_value = {'error': "model 'nomic-embed-text' not found"}
        mock_post.return_value = mock_resp

        with self.assertRaises(EmbeddingModelNotFoundError) as ctx:
            generate_embedding('What is RAG?')
        self.assertIn('nomic-embed-text', str(ctx.exception))
        self.assertIn('ollama pull', str(ctx.exception))


class VectorStoreAndManagementCommandTests(TestCase):
    """Tests for building the FAISS index and chunk ID mapping locally."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()
        self.temp_vectorstore_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)
        shutil.rmtree(self.temp_vectorstore_dir, ignore_errors=True)

    def _create_sample_document_with_chunks(self) -> Document:
        pdf_bytes = build_pdf_bytes(['AI overview', 'RAG overview'])
        uploaded = SimpleUploadedFile('guide.pdf', pdf_bytes, content_type='application/pdf')
        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            document = Document.objects.create(
                title='AI Study Guide',
                file=uploaded,
                status=Document.ProcessingStatus.COMPLETED,
                page_count=2,
            )
        DocumentChunk.objects.create(
            document=document,
            chunk_index=0,
            page_number=1,
            text='Machine learning models learn patterns from labeled data.',
        )
        DocumentChunk.objects.create(
            document=document,
            chunk_index=1,
            page_number=2,
            text='Retrieval-Augmented Generation pairs FAISS search with local LLMs.',
        )
        return document

    def test_build_vector_index_with_no_chunks_warns_cleanly(self):
        out = StringIO()
        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            call_command('build_vector_index', stdout=out)

        self.assertIn('No document chunks found', out.getvalue())
        self.assertFalse((Path(self.temp_vectorstore_dir) / INDEX_FILENAME).exists())

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_build_vector_index_creates_faiss_and_mapping_files(self, _mock_post):
        self._create_sample_document_with_chunks()
        out = StringIO()

        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            call_command('build_vector_index', stdout=out)

        index_path = Path(self.temp_vectorstore_dir) / INDEX_FILENAME
        mapping_path = Path(self.temp_vectorstore_dir) / MAPPING_FILENAME
        self.assertTrue(index_path.exists())
        self.assertTrue(mapping_path.exists())
        self.assertIn('Successfully indexed 2 chunk(s)', out.getvalue())

        mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
        self.assertEqual(mapping['dimension'], 4)
        self.assertEqual(len(mapping['chunk_ids']), 2)

    @patch(
        'documents.services.embeddings.requests.post',
        side_effect=requests.ConnectionError('Connection refused'),
    )
    def test_build_vector_index_raises_command_error_when_ollama_missing(self, _mock_post):
        self._create_sample_document_with_chunks()
        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            with self.assertRaises(CommandError) as ctx:
                call_command('build_vector_index')
        self.assertIn('Could not connect to Ollama', str(ctx.exception))


class DocumentSearchAPITests(APITestCase):
    """Test suite for POST /api/documents/search/ with mocked Ollama responses."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()
        self.temp_vectorstore_dir = tempfile.mkdtemp()
        self.search_url = reverse('documents:document-search')

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)
        shutil.rmtree(self.temp_vectorstore_dir, ignore_errors=True)

    def _seed_indexed_chunks(self) -> Document:
        pdf_bytes = build_pdf_bytes(['ML page', 'RAG page'])
        uploaded = SimpleUploadedFile('rag_notes.pdf', pdf_bytes, content_type='application/pdf')
        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            document = Document.objects.create(
                title='RAG Architecture Notes',
                file=uploaded,
                status=Document.ProcessingStatus.COMPLETED,
                page_count=2,
            )
        DocumentChunk.objects.create(
            document=document,
            chunk_index=0,
            page_number=1,
            text='Machine learning includes supervised and unsupervised methods.',
        )
        DocumentChunk.objects.create(
            document=document,
            chunk_index=1,
            page_number=2,
            text='Retrieval-Augmented Generation retrieves context chunks from FAISS.',
        )
        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response),
        ):
            call_command('build_vector_index', stdout=StringIO())
        return document

    @patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response)
    def test_semantic_search_returns_ranked_chunks_with_metadata(self, _mock_post):
        self._seed_indexed_chunks()

        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            response = self.client.post(
                self.search_url,
                {'query': 'How does RAG retrieval work?', 'top_k': 2},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['results_count'], 2)

        top_hit = response.data['results'][0]
        self.assertEqual(top_hit['document_title'], 'RAG Architecture Notes')
        self.assertEqual(top_hit['page_number'], 2)
        self.assertIn('Retrieval-Augmented Generation', top_hit['text'])
        self.assertGreater(top_hit['score'], response.data['results'][1]['score'])

    def test_semantic_search_rejects_empty_query(self):
        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            response = self.client.post(
                self.search_url,
                {'query': '   '},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('errors', response.data)

    def test_semantic_search_handles_missing_or_empty_index(self):
        with override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)):
            response = self.client.post(
                self.search_url,
                {'query': 'What is AI?'},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn('build_vector_index', response.data['error'])

    def test_semantic_search_handles_unavailable_ollama(self):
        self._seed_indexed_chunks()

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch(
                'documents.services.embeddings.requests.post',
                side_effect=requests.ConnectionError('Connection refused'),
            ),
        ):
            response = self.client.post(
                self.search_url,
                {'query': 'What is RAG?'},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertIn('Could not connect to Ollama', response.data['error'])

    def test_semantic_search_handles_missing_ollama_model(self):
        self._seed_indexed_chunks()
        missing_model_resp = MagicMock()
        missing_model_resp.status_code = 404
        missing_model_resp.json.return_value = {'error': "model 'nomic-embed-text' not found"}

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', return_value=missing_model_resp),
        ):
            response = self.client.post(
                self.search_url,
                {'query': 'What is RAG?'},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertIn('ollama pull', response.data['error'])


class DocumentListAPITests(APITestCase):
    """Test suite for GET /api/documents/."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()
        self.list_url = reverse('documents:document-list')

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)

    def test_list_documents_empty(self):
        response = self.client.get(self.list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['count'], 0)
        self.assertEqual(response.data['documents'], [])

    def test_list_documents_returns_uploaded_documents(self):
        pdf_bytes = build_pdf_bytes(['Sample document text'])
        uploaded = SimpleUploadedFile('notes.pdf', pdf_bytes, content_type='application/pdf')

        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            document = Document.objects.create(
                title='Study Notes',
                file=uploaded,
                status=Document.ProcessingStatus.COMPLETED,
                page_count=1,
                extracted_text='Sample document text',
            )
            DocumentChunk.objects.create(
                document=document,
                chunk_index=0,
                page_number=1,
                text='Sample document text',
            )

        response = self.client.get(self.list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['count'], 1)
        item = response.data['documents'][0]
        self.assertEqual(item['id'], document.id)
        self.assertEqual(item['title'], 'Study Notes')
        self.assertEqual(item['status'], Document.ProcessingStatus.COMPLETED)
        self.assertEqual(item['page_count'], 1)
        self.assertEqual(item['chunk_count'], 1)


class DocumentDeleteAPITests(APITestCase):
    """Test suite for DELETE /api/documents/<document_id>/."""

    def setUp(self):
        self.temp_media_dir = tempfile.mkdtemp()
        self.temp_vectorstore_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media_dir, ignore_errors=True)
        shutil.rmtree(self.temp_vectorstore_dir, ignore_errors=True)

    def _create_doc_with_chunks(self, title: str, filename: str, text: str) -> Document:
        pdf_bytes = build_pdf_bytes([text])
        uploaded = SimpleUploadedFile(filename, pdf_bytes, content_type='application/pdf')
        with override_settings(MEDIA_ROOT=self.temp_media_dir):
            document = Document.objects.create(
                title=title,
                file=uploaded,
                status=Document.ProcessingStatus.COMPLETED,
                page_count=1,
                extracted_text=text,
            )
        DocumentChunk.objects.create(
            document=document,
            chunk_index=0,
            page_number=1,
            text=text,
        )
        return document

    def test_delete_document_cleans_db_file_and_updates_faiss_index(self):
        doc_one = self._create_doc_with_chunks(
            'RAG Guide',
            'rag.pdf',
            'Retrieval-Augmented Generation uses FAISS vector search.',
        )
        doc_two = self._create_doc_with_chunks(
            'ML Guide',
            'ml.pdf',
            'Machine learning includes supervised learning models.',
        )

        doc_one_file_path = Path(self.temp_media_dir) / doc_one.file.name
        doc_two_file_path = Path(self.temp_media_dir) / doc_two.file.name
        self.assertTrue(doc_one_file_path.exists())
        self.assertTrue(doc_two_file_path.exists())

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response),
        ):
            call_command('build_vector_index', stdout=StringIO())

        delete_url = reverse('documents:document-detail', kwargs={'document_id': doc_one.id})
        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            response = self.client.delete(delete_url)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['deleted_document_id'], doc_one.id)
        self.assertEqual(response.data['deleted_chunks_count'], 1)
        self.assertEqual(response.data['removed_vectors_count'], 1)

        # DB record, chunks, and PDF file for doc_one are removed; doc_two remains intact.
        self.assertFalse(Document.objects.filter(id=doc_one.id).exists())
        self.assertEqual(DocumentChunk.objects.filter(document_id=doc_one.id).count(), 0)
        self.assertFalse(doc_one_file_path.exists())
        self.assertTrue(Document.objects.filter(id=doc_two.id).exists())
        self.assertTrue(doc_two_file_path.exists())

        # FAISS mapping & search results must only include doc_two's chunks.
        mapping = json.loads(
            (Path(self.temp_vectorstore_dir) / MAPPING_FILENAME).read_text(encoding='utf-8')
        )
        expected_remaining_ids = list(
            DocumentChunk.objects.filter(document=doc_two).values_list('id', flat=True)
        )
        self.assertEqual(mapping['chunk_ids'], expected_remaining_ids)

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response),
        ):
            hits = search_similar_chunks('Retrieval-Augmented Generation FAISS', top_k=5)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].document_id, doc_two.id)

    def test_delete_last_indexed_document_removes_empty_faiss_files(self):
        doc = self._create_doc_with_chunks(
            'Only Doc',
            'only.pdf',
            'Retrieval-Augmented Generation with FAISS.',
        )

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            patch('documents.services.embeddings.requests.post', side_effect=_mock_ollama_embed_response),
        ):
            call_command('build_vector_index', stdout=StringIO())

        delete_url = reverse('documents:document-detail', kwargs={'document_id': doc.id})
        with override_settings(
            MEDIA_ROOT=self.temp_media_dir,
            VECTORSTORE_DIR=Path(self.temp_vectorstore_dir),
        ):
            response = self.client.delete(delete_url)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertFalse((Path(self.temp_vectorstore_dir) / INDEX_FILENAME).exists())
        self.assertFalse((Path(self.temp_vectorstore_dir) / MAPPING_FILENAME).exists())

        with (
            override_settings(VECTORSTORE_DIR=Path(self.temp_vectorstore_dir)),
            self.assertRaises(EmptyVectorIndexError),
        ):
            search_similar_chunks('FAISS', top_k=3)

    def test_delete_document_returns_404_when_missing(self):
        delete_url = reverse('documents:document-detail', kwargs={'document_id': 99999})
        response = self.client.delete(delete_url)
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn('not found', response.data['error'].lower())

    def test_delete_document_returns_400_on_invalid_id(self):
        for bad_id in ('abc', '0'):
            delete_url = reverse('documents:document-detail', kwargs={'document_id': bad_id})
            response = self.client.delete(delete_url)
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
            self.assertIn('positive integer', response.data['error'].lower())
