"""API views for uploading PDFs, extracting text, storing chunks, and semantic search."""

from pathlib import Path

from django.db import transaction
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from chat.services.suggestions import invalidate_document_suggestions
from documents.models import Document
from documents.serializers import (
    DocumentResponseSerializer,
    DocumentUploadSerializer,
    SemanticSearchResultSerializer,
    SemanticSearchSerializer,
)
from documents.services.chunker import save_document_chunks
from documents.services.embeddings import (
    EmbeddingModelNotFoundError,
    EmbeddingServiceError,
    OllamaUnavailableError,
)
from documents.services.pdf_extractor import PDFExtractionError, extract_text_from_pdf
from documents.services.vector_store import (
    EmptyVectorIndexError,
    VectorStoreError,
    add_chunks_to_index,
    remove_chunks_from_index,
    search_similar_chunks,
)


class DocumentListView(APIView):
    """Return uploaded documents ordered by most recent first."""

    def get(self, request):
        documents = Document.objects.all()
        serializer = DocumentResponseSerializer(documents, many=True)
        return Response(
            {
                'count': len(serializer.data),
                'documents': serializer.data,
            },
            status=status.HTTP_200_OK,
        )


class DocumentUploadView(APIView):
    """Accept a PDF upload, extract page-wise text with PyMuPDF, and store chunks in MySQL."""

    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        serializer = DocumentUploadSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    'message': 'Invalid PDF upload request.',
                    'errors': serializer.errors,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        uploaded_file = serializer.validated_data['file']
        raw_title = (serializer.validated_data.get('title') or '').strip()
        title = raw_title or Path(uploaded_file.name).stem[:255]

        document = Document.objects.create(
            title=title,
            file=uploaded_file,
            status=Document.ProcessingStatus.PROCESSING,
        )

        try:
            result = extract_text_from_pdf(document.file.path)
        except PDFExtractionError as exc:
            document.status = Document.ProcessingStatus.FAILED
            document.error_message = str(exc)
            document.save(update_fields=['status', 'error_message'])
            return Response(
                {
                    'message': 'PDF uploaded, but text extraction failed.',
                    'error': str(exc),
                    'document': DocumentResponseSerializer(document).data,
                },
                status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        document.page_count = result.page_count

        if not result.has_text:
            with transaction.atomic():
                document.extracted_text = ''
                document.status = Document.ProcessingStatus.NO_TEXT
                document.error_message = (
                    'No extractable text was found in this PDF. '
                    'It may be a scanned or image-only document.'
                )
                document.save(
                    update_fields=['extracted_text', 'page_count', 'status', 'error_message']
                )
                save_document_chunks(document, [])
            return Response(
                {
                    'message': (
                        'PDF uploaded, but no extractable text was found '
                        '(the file may be scanned or image-only).'
                    ),
                    'document': DocumentResponseSerializer(document).data,
                },
                status=status.HTTP_201_CREATED,
            )

        with transaction.atomic():
            document.extracted_text = result.text
            document.error_message = ''
            document.save(
                update_fields=['extracted_text', 'page_count', 'error_message']
            )
            created_chunks = save_document_chunks(document, result.pages)

        try:
            index_result = add_chunks_to_index(created_chunks)
        except (OllamaUnavailableError, EmbeddingModelNotFoundError) as exc:
            document.status = Document.ProcessingStatus.FAILED
            document.error_message = str(exc)
            document.save(update_fields=['status', 'error_message'])
            return Response(
                {
                    'message': 'PDF text and chunks were saved, but automatic FAISS indexing failed.',
                    'error': str(exc),
                    'document': DocumentResponseSerializer(document).data,
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except EmbeddingServiceError as exc:
            document.status = Document.ProcessingStatus.FAILED
            document.error_message = str(exc)
            document.save(update_fields=['status', 'error_message'])
            return Response(
                {
                    'message': 'PDF text and chunks were saved, but embedding generation failed.',
                    'error': str(exc),
                    'document': DocumentResponseSerializer(document).data,
                },
                status=status.HTTP_502_BAD_GATEWAY,
            )
        except VectorStoreError as exc:
            document.status = Document.ProcessingStatus.FAILED
            document.error_message = str(exc)
            document.save(update_fields=['status', 'error_message'])
            return Response(
                {
                    'message': 'PDF text and chunks were saved, but updating the FAISS index failed.',
                    'error': str(exc),
                    'document': DocumentResponseSerializer(document).data,
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        document.status = Document.ProcessingStatus.COMPLETED
        document.error_message = ''
        document.save(update_fields=['status', 'error_message'])

        return Response(
            {
                'message': 'PDF uploaded, text extracted, chunks stored, and indexed successfully.',
                'indexed_chunks': index_result.chunks_indexed,
                'document': DocumentResponseSerializer(document).data,
            },
            status=status.HTTP_201_CREATED,
        )


class DocumentSearchView(APIView):
    """Embed a user query with Ollama and return top matching chunks from FAISS."""

    def post(self, request):
        serializer = SemanticSearchSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    'message': 'Invalid semantic search request.',
                    'errors': serializer.errors,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        query = serializer.validated_data['query']
        top_k = serializer.validated_data['top_k']

        try:
            results = search_similar_chunks(query=query, top_k=top_k)
        except EmptyVectorIndexError as exc:
            return Response(
                {
                    'message': 'Vector index is empty or not built yet.',
                    'error': str(exc),
                },
                status=status.HTTP_404_NOT_FOUND,
            )
        except OllamaUnavailableError as exc:
            return Response(
                {
                    'message': 'Local Ollama service is unavailable.',
                    'error': str(exc),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except EmbeddingModelNotFoundError as exc:
            return Response(
                {
                    'message': 'Configured Ollama embedding model is missing.',
                    'error': str(exc),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except EmbeddingServiceError as exc:
            return Response(
                {
                    'message': 'Failed to generate query embedding.',
                    'error': str(exc),
                },
                status=status.HTTP_502_BAD_GATEWAY,
            )
        except VectorStoreError as exc:
            return Response(
                {
                    'message': 'Failed to query the local FAISS index.',
                    'error': str(exc),
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return Response(
            {
                'query': query,
                'top_k': top_k,
                'results_count': len(results),
                'results': SemanticSearchResultSerializer(results, many=True).data,
            },
            status=status.HTTP_200_OK,
        )


class DocumentDetailView(APIView):
    """Delete an uploaded document, its chunks, stored PDF file, and FAISS index entries."""

    def delete(self, request, document_id: str):
        try:
            doc_id = int(document_id)
            if doc_id < 1:
                raise ValueError
        except (TypeError, ValueError):
            return Response(
                {
                    'message': 'Invalid document ID.',
                    'error': 'Document ID must be a positive integer.',
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            document = Document.objects.get(id=doc_id)
        except Document.DoesNotExist:
            return Response(
                {
                    'message': 'Document not found.',
                    'error': f'Document with id {doc_id} was not found.',
                },
                status=status.HTTP_404_NOT_FOUND,
            )

        doc_title = document.title or document.file.name
        chunk_ids = set(document.chunks.values_list('id', flat=True))
        file_name = document.file.name if document.file else ''
        file_storage = document.file.storage if document.file else None

        with transaction.atomic():
            document.delete()

        try:
            removed_vectors = remove_chunks_from_index(chunk_ids)
        except VectorStoreError as exc:
            return Response(
                {
                    'message': 'Document was deleted from the database, but updating the FAISS index failed.',
                    'error': str(exc),
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        if file_name and file_storage and file_storage.exists(file_name):
            file_storage.delete(file_name)

        invalidate_document_suggestions(doc_id)

        return Response(
            {
                'message': f"Document '{doc_title}' deleted successfully.",
                'deleted_document_id': doc_id,
                'deleted_chunks_count': len(chunk_ids),
                'removed_vectors_count': removed_vectors,
            },
            status=status.HTTP_200_OK,
        )
