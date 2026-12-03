"""API views for RAG question answering."""

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from chat.serializers import AskQuestionSerializer, SourceReferenceSerializer
from chat.services.llm import (
    LLMModelNotFoundError,
    LLMServiceError,
    LLMUnavailableError,
)
from chat.services.rag import (
    DocumentNotFoundError,
    NoRelevantContextError,
    answer_question,
)
from chat.services.suggestions import generate_suggested_questions
from documents.models import Document
from documents.services.embeddings import (
    EmbeddingModelNotFoundError,
    EmbeddingServiceError,
    OllamaUnavailableError,
)
from documents.services.vector_store import EmptyVectorIndexError, VectorStoreError


class AskQuestionView(APIView):
    """Answer a user question from indexed PDF chunks using FAISS and Ollama."""

    def post(self, request):
        serializer = AskQuestionSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    'message': 'Invalid question request.',
                    'errors': serializer.errors,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        question = serializer.validated_data['question']
        document_id = serializer.validated_data.get('document_id')
        top_k = serializer.validated_data['top_k']

        try:
            rag_result = answer_question(
                question=question,
                document_id=document_id,
                top_k=top_k,
            )
        except DocumentNotFoundError as exc:
            return Response(
                {
                    'message': 'Requested document was not found.',
                    'error': str(exc),
                },
                status=status.HTTP_404_NOT_FOUND,
            )
        except EmptyVectorIndexError as exc:
            return Response(
                {
                    'message': 'Vector index is empty or not built yet.',
                    'error': str(exc),
                },
                status=status.HTTP_404_NOT_FOUND,
            )
        except NoRelevantContextError as exc:
            return Response(
                {
                    'message': 'No relevant context found.',
                    'error': str(exc),
                },
                status=status.HTTP_404_NOT_FOUND,
            )
        except (OllamaUnavailableError, LLMUnavailableError) as exc:
            return Response(
                {
                    'message': 'Local Ollama service is unavailable.',
                    'error': str(exc),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except (EmbeddingModelNotFoundError, LLMModelNotFoundError) as exc:
            return Response(
                {
                    'message': 'Configured Ollama model is missing.',
                    'error': str(exc),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except (EmbeddingServiceError, LLMServiceError) as exc:
            return Response(
                {
                    'message': 'Ollama failed while processing the request.',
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
                'question': rag_result.question,
                'answer': rag_result.answer,
                'model': rag_result.model,
                'sources_count': len(rag_result.sources),
                'sources': SourceReferenceSerializer(rag_result.sources, many=True).data,
            },
            status=status.HTTP_200_OK,
        )


class SuggestedQuestionsView(APIView):
    """Return 2 document-specific suggested questions plus the permanent summary prompt."""

    def get(self, request):
        raw_doc_id = request.query_params.get('document_id')
        document = None

        if raw_doc_id not in (None, ''):
            try:
                doc_id = int(raw_doc_id)
                if doc_id < 1:
                    raise ValueError
            except ValueError:
                return Response(
                    {
                        'message': 'Invalid document_id parameter.',
                        'error': 'document_id must be a positive integer.',
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            try:
                document = Document.objects.get(id=doc_id)
            except Document.DoesNotExist:
                return Response(
                    {
                        'message': 'Requested document was not found.',
                        'error': f'Document with id {doc_id} was not found.',
                    },
                    status=status.HTTP_404_NOT_FOUND,
                )

        suggestions, used_fallback = generate_suggested_questions(document=document)
        return Response(
            {
                'document_id': document.id if document else None,
                'suggestions': suggestions,
                'used_fallback': used_fallback,
            },
            status=status.HTTP_200_OK,
        )
