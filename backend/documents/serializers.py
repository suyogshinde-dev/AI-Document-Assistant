"""Serializers for document upload, semantic search, and API responses."""

from rest_framework import serializers

from documents.models import Document
from documents.validators import validate_pdf_file

PREVIEW_CHAR_LIMIT = 300


class DocumentUploadSerializer(serializers.ModelSerializer):
    """Validates incoming PDF upload requests."""

    title = serializers.CharField(max_length=255, required=False, allow_blank=True)
    file = serializers.FileField(validators=[validate_pdf_file])

    class Meta:
        model = Document
        fields = ('title', 'file')


class DocumentResponseSerializer(serializers.ModelSerializer):
    """Serializes stored document metadata, chunk count, and a preview of extracted text."""

    extracted_text_length = serializers.SerializerMethodField()
    extracted_text_preview = serializers.SerializerMethodField()
    chunk_count = serializers.SerializerMethodField()

    class Meta:
        model = Document
        fields = (
            'id',
            'title',
            'file',
            'uploaded_at',
            'status',
            'page_count',
            'chunk_count',
            'extracted_text_length',
            'extracted_text_preview',
            'error_message',
        )

    def get_extracted_text_length(self, obj: Document) -> int:
        return len(obj.extracted_text)

    def get_extracted_text_preview(self, obj: Document) -> str:
        if len(obj.extracted_text) <= PREVIEW_CHAR_LIMIT:
            return obj.extracted_text
        return f'{obj.extracted_text[:PREVIEW_CHAR_LIMIT]}...'

    def get_chunk_count(self, obj: Document) -> int:
        return obj.chunks.count()


class SemanticSearchSerializer(serializers.Serializer):
    """Validates incoming semantic search queries."""

    query = serializers.CharField(required=True, allow_blank=True)
    top_k = serializers.IntegerField(required=False, default=5, min_value=1, max_value=20)

    def validate_query(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError('Search query cannot be empty.')
        return cleaned


class SemanticSearchResultSerializer(serializers.Serializer):
    """Serializes a single semantic similarity search match."""

    chunk_id = serializers.IntegerField()
    document_id = serializers.IntegerField()
    document_title = serializers.CharField()
    page_number = serializers.IntegerField()
    chunk_index = serializers.IntegerField()
    score = serializers.FloatField()
    text = serializers.CharField()
