"""URL routes for the documents app."""

from django.urls import path

from documents.views import DocumentListView, DocumentSearchView, DocumentUploadView

app_name = 'documents'

urlpatterns = [
    path('', DocumentListView.as_view(), name='document-list'),
    path('upload/', DocumentUploadView.as_view(), name='document-upload'),
    path('search/', DocumentSearchView.as_view(), name='document-search'),
]
