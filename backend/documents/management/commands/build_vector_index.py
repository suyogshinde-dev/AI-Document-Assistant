"""Management command to embed stored DocumentChunk rows and build the FAISS index."""

from django.core.management.base import BaseCommand, CommandError

from documents.services.embeddings import EmbeddingServiceError
from documents.services.vector_store import VectorStoreError, build_faiss_index


class Command(BaseCommand):
    help = 'Generate Ollama embeddings for all stored DocumentChunk rows and rebuild the FAISS index.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--batch-size',
            type=int,
            default=32,
            help='Number of text chunks sent per Ollama embedding request (default: 32).',
        )

    def handle(self, *args, **options):
        batch_size = options['batch_size']
        try:
            result = build_faiss_index(batch_size=batch_size)
        except (EmbeddingServiceError, VectorStoreError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

        if result.chunks_indexed == 0:
            self.stdout.write(
                self.style.WARNING(
                    'No document chunks found in the database. Upload a PDF first.'
                )
            )
            return

        self.stdout.write(
            self.style.SUCCESS(
                f'Successfully indexed {result.chunks_indexed} chunk(s) '
                f'(dimension={result.dimension}).\n'
                f'FAISS index: {result.index_path}\n'
                f'Chunk mapping: {result.mapping_path}'
            )
        )
