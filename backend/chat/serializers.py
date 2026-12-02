"""Serializers for RAG question answering."""

from rest_framework import serializers

from chat.services.rag import DEFAULT_RAG_TOP_K


class AskQuestionSerializer(serializers.Serializer):
    """Validates incoming RAG question-answering requests."""

    question = serializers.CharField(required=True, allow_blank=True)
    document_id = serializers.IntegerField(required=False, allow_null=True, min_value=1)
    top_k = serializers.IntegerField(
        required=False,
        default=DEFAULT_RAG_TOP_K,
        min_value=1,
        max_value=20,
    )

    def validate_question(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError('Question cannot be empty.')
        return cleaned


class SourceReferenceSerializer(serializers.Serializer):
    """Serializes a retrieved chunk citation returned alongside an answer."""

    chunk_id = serializers.IntegerField()
    document_id = serializers.IntegerField()
    document_title = serializers.CharField()
    page_number = serializers.IntegerField()
    chunk_index = serializers.IntegerField()
    score = serializers.FloatField()
    text = serializers.CharField()
