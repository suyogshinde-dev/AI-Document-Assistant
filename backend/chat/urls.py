"""URL routes for the chat app."""

from django.urls import path

from chat.views import AskQuestionView, SuggestedQuestionsView

app_name = 'chat'

urlpatterns = [
    path('ask/', AskQuestionView.as_view(), name='chat-ask'),
    path('suggestions/', SuggestedQuestionsView.as_view(), name='chat-suggestions'),
]
