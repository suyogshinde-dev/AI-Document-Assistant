"""API views for uploading PDFs, extracting text, storing chunks, and semantic search."""

from pathlib import Path

from django.db import transaction
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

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
            document.status = Document.ProcessingStatus.COMPLETED
            document.error_message = ''
            document.save(
                update_fields=['extracted_text', 'page_count', 'status', 'error_message']
            )
            save_document_chunks(document, result.pages)

        return Response(
            {
                'message': 'PDF uploaded, text extracted, and chunks stored successfully.',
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
