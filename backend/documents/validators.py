"""Validation helpers for uploaded document files."""

import os

from django.core.exceptions import ValidationError

MAX_PDF_SIZE_MB = 10
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
PDF_MAGIC_HEADER = b'%PDF-'


def validate_pdf_file(uploaded_file) -> None:
    """Ensure the uploaded file is a non-empty PDF within the allowed size limit."""
    if uploaded_file.size == 0:
        raise ValidationError('The uploaded file is empty.')

    if uploaded_file.size > MAX_PDF_SIZE_BYTES:
        raise ValidationError(f'File size must not exceed {MAX_PDF_SIZE_MB} MB.')

    extension = os.path.splitext(uploaded_file.name)[1].lower()
    if extension != '.pdf':
        raise ValidationError('Only PDF files (.pdf) are allowed.')

    # Verify the PDF magic header so renamed non-PDF files are rejected early.
    uploaded_file.seek(0)
    header = uploaded_file.read(len(PDF_MAGIC_HEADER))
    uploaded_file.seek(0)
    if header != PDF_MAGIC_HEADER:
        raise ValidationError('The uploaded file is not a valid PDF document.')
