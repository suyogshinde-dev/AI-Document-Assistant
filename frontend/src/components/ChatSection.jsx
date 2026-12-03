import { useEffect, useRef, useState } from 'react';
import { askDocumentQuestion, fetchSuggestedQuestions } from '../services/api';
import {
  BookIcon,
  BotIcon,
  ChatBubbleIcon,
  SearchDocIcon,
  SendIcon,
  SparklesIcon,
  UserIcon,
} from './Icons';
import SourceCitations from './SourceCitations';

const PERMANENT_SUGGESTION = 'Summarize this document';
const FALLBACK_SUGGESTIONS = [
  'What are the main topics covered in this document?',
  'What key concepts or terms are explained here?',
  PERMANENT_SUGGESTION,
];

function formatTimestamp(date) {
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function ChatSection({
  documents = [],
  selectedDocumentId = '',
  onSelectDocument,
  isLoadingDocuments = false,
}) {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([]);
  const [isAsking, setIsAsking] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');
  const [suggestedQuestions, setSuggestedQuestions] = useState(FALLBACK_SUGGESTIONS);
  const [isLoadingSuggestions, setIsLoadingSuggestions] = useState(false);
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isAsking]);

  useEffect(() => {
    if (isLoadingDocuments) {
      return;
    }

    if (documents.length === 0 && !selectedDocumentId) {
      setSuggestedQuestions(FALLBACK_SUGGESTIONS);
      setIsLoadingSuggestions(false);
      return;
    }

    let isCancelled = false;

    async function loadSuggestions() {
      setIsLoadingSuggestions(true);
      try {
        const data = await fetchSuggestedQuestions(selectedDocumentId || null);
        if (isCancelled) {
          return;
        }
        const received = Array.isArray(data?.suggestions) ? data.suggestions : [];
        const dynamicOnly = received.filter(
          (item) => item && item.toLowerCase() !== PERMANENT_SUGGESTION.toLowerCase()
        );
        const nextList =
          dynamicOnly.length > 0
            ? [...dynamicOnly.slice(0, 2), PERMANENT_SUGGESTION]
            : FALLBACK_SUGGESTIONS;
        setSuggestedQuestions(nextList);
      } catch {
        if (!isCancelled) {
          setSuggestedQuestions(FALLBACK_SUGGESTIONS);
        }
      } finally {
        if (!isCancelled) {
          setIsLoadingSuggestions(false);
        }
      }
    }

    loadSuggestions();

    return () => {
      isCancelled = true;
    };
  }, [selectedDocumentId, documents.length, isLoadingDocuments]);

  async function submitQuestion(rawQuestion) {
    const trimmed = rawQuestion.trim();
    if (!trimmed) {
      setErrorMessage('Please enter a question before submitting.');
      return;
    }

    if (isAsking) {
      return;
    }

    setErrorMessage('');
    setIsAsking(true);

    const userMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      text: trimmed,
      timestamp: formatTimestamp(new Date()),
    };

    setMessages((prev) => [...prev, userMessage]);
    setQuestion('');

    try {
      const response = await askDocumentQuestion({
        question: trimmed,
        documentId: selectedDocumentId || null,
        topK: 4,
      });

      const assistantMessage = {
        id: `assistant-${Date.now()}`,
        role: 'assistant',
        text: response.answer,
        model: response.model,
        timestamp: formatTimestamp(new Date()),
        sources: Array.isArray(response.sources) ? response.sources : [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      setMessages((prev) => prev.filter((item) => item.id !== userMessage.id));
      setErrorMessage(
        error.message || 'Unable to get an answer from the RAG backend.'
      );
      setQuestion(trimmed);
    } finally {
      setIsAsking(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    submitQuestion(question);
  }

  function handleSelectSample(sample) {
    setQuestion(sample);
    setErrorMessage('');
    inputRef.current?.focus();
  }

  return (
    <section className="panel-card chat-panel" aria-labelledby="chat-heading">
      <div className="chat-header-bar">
        <div className="panel-header-row">
          <div className="panel-icon-badge">
            <ChatBubbleIcon className="icon-md" />
          </div>
          <div className="panel-header">
            <h2 id="chat-heading" className="panel-title">
              Document Q&amp;A Chat
            </h2>
            <p className="panel-subtitle">
              Ask questions about your uploaded documents. Get accurate answers
              with source citations.
            </p>
          </div>
        </div>

        <div className="document-select-pill">
          <BookIcon className="icon-sm selector-book-icon" />
          <label htmlFor="document-select" className="visually-hidden-input">
            Select target document
          </label>
          <select
            id="document-select"
            className="document-select"
            value={selectedDocumentId}
            onChange={(event) => onSelectDocument?.(event.target.value)}
            disabled={isLoadingDocuments || isAsking}
            aria-label="Target document for questions"
          >
            <option value="">All Indexed Documents</option>
            {documents.map((doc) => (
              <option key={doc.id} value={String(doc.id)}>
                {doc.title}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="suggested-questions-bar">
        <span className="suggested-label">
          <SparklesIcon className="icon-xs suggested-sparkle-icon" />
          <span>Try these questions:</span>
        </span>
        <div className="sample-prompts" aria-label="Suggested questions">
          {suggestedQuestions.map((sample) => (
            <button
              key={sample}
              type="button"
              className="sample-prompt-pill"
              onClick={() => handleSelectSample(sample)}
            >
              {sample}
            </button>
          ))}
          {isLoadingSuggestions && (
            <span className="suggestions-refreshing-note" aria-live="polite">
              Updating...
            </span>
          )}
        </div>
      </div>

      <div
        className={`chat-messages-area${
          messages.length === 0 && !isAsking ? ' is-empty' : ''
        }`}
      >
        {messages.length === 0 && !isAsking ? (
          <div className="chat-empty-card">
            <div className="chat-empty-avatar" aria-hidden="true">
              <BotIcon className="icon-lg" />
            </div>
            <p className="chat-empty-title">Ready to answer from your PDFs</p>
            <p className="chat-empty-description">
              Choose a document from the selector above or click one of the
              suggested questions to start a grounded conversation.
            </p>
          </div>
        ) : (
          <div className="chat-thread">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`chat-message-row chat-message-${msg.role}`}
              >
                {msg.role === 'assistant' && (
                  <div className="chat-avatar chat-avatar-bot" aria-hidden="true">
                    <BotIcon className="icon-sm" />
                  </div>
                )}

                <div className="chat-message-content">
                  <div className="chat-bubble">
                    {msg.role === 'assistant' && (
                      <p className="assistant-name">
                        Assistant{msg.model ? ` (${msg.model})` : ''}
                      </p>
                    )}
                    <p className="chat-bubble-text">{msg.text}</p>
                  </div>

                  {msg.timestamp && (
                    <span className="chat-timestamp">{msg.timestamp}</span>
                  )}

                  {msg.role === 'assistant' && (
                    <SourceCitations sources={msg.sources} messageId={msg.id} />
                  )}
                </div>

                {msg.role === 'user' && (
                  <div className="chat-avatar chat-avatar-user" aria-hidden="true">
                    <UserIcon className="icon-sm" />
                  </div>
                )}
              </div>
            ))}

            {isAsking && (
              <div className="chat-message-row chat-message-assistant">
                <div className="chat-avatar chat-avatar-bot" aria-hidden="true">
                  <BotIcon className="icon-sm" />
                </div>
                <div className="chat-message-content">
                  <div className="chat-bubble chat-bubble-loading">
                    <span className="typing-dots" aria-hidden="true">
                      <span />
                      <span />
                      <span />
                    </span>
                    <span>Searching document chunks and generating answer...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      <div className="chat-composer-wrapper">
        {errorMessage && (
          <div
            className="status-alert status-alert-error"
            role="alert"
            aria-live="polite"
          >
            {errorMessage}
          </div>
        )}

        <form className="chat-input-form" onSubmit={handleSubmit}>
          <div className="chat-input-box">
            <span className="chat-input-icon" aria-hidden="true">
              <SearchDocIcon className="icon-sm" />
            </span>
            <input
              ref={inputRef}
              type="text"
              className="chat-input"
              placeholder="Ask a question about your documents..."
              aria-label="Ask a question about your documents"
              value={question}
              onChange={(event) => {
                setQuestion(event.target.value);
                if (errorMessage) {
                  setErrorMessage('');
                }
              }}
              disabled={isAsking}
            />
          </div>
          <button
            type="submit"
            className="chat-submit-btn"
            disabled={!question.trim() || isAsking}
            aria-label="Ask question"
          >
            {isAsking ? (
              <span className="btn-loading-content">
                <span className="spinner" aria-hidden="true" />
                <span>Asking...</span>
              </span>
            ) : (
              <span className="btn-loading-content">
                <SendIcon className="icon-sm" />
                <span>Ask</span>
              </span>
            )}
          </button>
        </form>
      </div>
    </section>
  );
}

export default ChatSection;
