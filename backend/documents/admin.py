"""Django Admin configuration for the documents app."""

from django.contrib import admin

from documents.models import Document, DocumentChunk


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('id', 'title', 'status', 'page_count', 'uploaded_at')
    list_filter = ('status', 'uploaded_at')
    search_fields = ('title',)
    readonly_fields = ('uploaded_at', 'status', 'page_count', 'extracted_text', 'error_message')


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ('id', 'document', 'chunk_index', 'page_number', 'created_at')
    list_filter = ('page_number', 'created_at')
    search_fields = ('text', 'document__title')
    readonly_fields = ('created_at',)
