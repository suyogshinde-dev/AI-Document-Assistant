"""URL routes for the chat app."""

from django.urls import path

from chat.views import AskQuestionView

app_name = 'chat'

urlpatterns = [
    path('ask/', AskQuestionView.as_view(), name='chat-ask'),
]
