"""PyMuPDF text extraction service for uploaded PDF documents."""

from dataclasses import dataclass

import pymupdf


class PDFExtractionError(Exception):
    """Raised when a PDF file cannot be opened or parsed."""


@dataclass(frozen=True)
class PageText:
    """Extracted plain text for a single 1-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result from extracting page-wise and combined text out of a PDF file."""

    text: str
    pages: list[PageText]
    page_count: int
    has_text: bool


def extract_text_from_pdf(file_path: str) -> PDFExtractionResult:
    """
    Extract plain text from every page of a PDF using PyMuPDF.

    Returns a PDFExtractionResult containing page-wise text (with 1-based page numbers),
    combined text, and total page count.
    Raises PDFExtractionError if the file is corrupted, unreadable, or encrypted.
    """
    try:
        with pymupdf.open(file_path) as pdf_doc:
            if pdf_doc.needs_pass:
                raise PDFExtractionError('Password-protected PDFs are not supported.')

            page_count = len(pdf_doc)
            pages: list[PageText] = []

            for page_number, page in enumerate(pdf_doc, start=1):
                page_text = page.get_text('text').strip()
                if page_text:
                    pages.append(PageText(page_number=page_number, text=page_text))

            full_text = '\n\n'.join(page.text for page in pages).strip()
            return PDFExtractionResult(
                text=full_text,
                pages=pages,
                page_count=page_count,
                has_text=bool(full_text),
            )
    except PDFExtractionError:
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise PDFExtractionError(f'Unable to extract text from PDF: {exc}') from exc
