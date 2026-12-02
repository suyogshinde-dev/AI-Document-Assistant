"""Project-level API views (such as service health checks)."""

from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response


@api_view(['GET'])
def health_check(request):
    """Return a basic health status response for the backend API."""
    return Response(
        {
            'status': 'ok',
            'service': 'ai-document-assistant-backend',
        },
        status=status.HTTP_200_OK,
    )
