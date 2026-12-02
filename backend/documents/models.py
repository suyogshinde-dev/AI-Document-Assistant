"""Database models for uploaded documents, extracted text, and text chunks."""

from django.db import models

from documents.validators import validate_pdf_file


class Document(models.Model):
    """Represents an uploaded PDF document and its extracted text."""

    class ProcessingStatus(models.TextChoices):
        PENDING = 'pending', 'Pending'
        PROCESSING = 'processing', 'Processing'
        COMPLETED = 'completed', 'Completed'
        NO_TEXT = 'no_text', 'No Extractable Text'
        FAILED = 'failed', 'Failed'

    title = models.CharField(max_length=255, blank=True)
    file = models.FileField(upload_to='documents/', validators=[validate_pdf_file])
    uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(
        max_length=20,
        choices=ProcessingStatus.choices,
        default=ProcessingStatus.PENDING,
    )
    extracted_text = models.TextField(blank=True, default='')
    page_count = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, default='')

    class Meta:
        ordering = ['-uploaded_at']

    def __str__(self) -> str:
        return self.title or self.file.name


class DocumentChunk(models.Model):
    """Represents a single chunk of text extracted from a specific page of a Document."""

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name='chunks',
    )
    chunk_index = models.PositiveIntegerField()
    text = models.TextField()
    page_number = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['chunk_index']
        constraints = [
            models.UniqueConstraint(
                fields=['document', 'chunk_index'],
                name='unique_document_chunk_index',
            ),
        ]

    def __str__(self) -> str:
        return f'{self.document} (chunk {self.chunk_index}, page {self.page_number})'
