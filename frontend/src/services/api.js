const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

/**
 * Extract the most helpful error message from a DRF JSON error payload.
 */
function parseErrorMessage(data, statusCode, fallbackPrefix = 'Request') {
  if (!data || typeof data !== 'object') {
    return `${fallbackPrefix} failed with status ${statusCode}.`;
  }

  if (data.errors && typeof data.errors === 'object') {
    const firstField = Object.keys(data.errors)[0];
    const fieldErrors = data.errors[firstField];
    if (Array.isArray(fieldErrors) && fieldErrors.length > 0) {
      return String(fieldErrors[0]);
    }
    if (typeof fieldErrors === 'string') {
      return fieldErrors;
    }
  }

  if (data.error) {
    return String(data.error);
  }

  if (data.message) {
    return String(data.message);
  }

  return `${fallbackPrefix} failed with status ${statusCode}.`;
}

async function requestJson(url, options, fallbackPrefix) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error(
      'Unable to reach the backend server. Make sure Django is running on http://127.0.0.1:8000.'
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    // Response was not JSON (e.g., proxy or server error page)
  }

  if (!response.ok) {
    throw new Error(parseErrorMessage(data, response.status, fallbackPrefix));
  }

  return data;
}

/**
 * Upload a PDF file to POST /api/documents/upload/ using the browser fetch API.
 */
export async function uploadPdfDocument(file, title = '') {
  const formData = new FormData();
  formData.append('file', file);

  const trimmedTitle = title.trim();
  if (trimmedTitle) {
    formData.append('title', trimmedTitle);
  }

  return requestJson(
    `${API_BASE_URL}/api/documents/upload/`,
    {
      method: 'POST',
      body: formData,
    },
    'Upload'
  );
}

/**
 * Fetch uploaded documents from GET /api/documents/.
 */
export async function fetchDocuments() {
  const data = await requestJson(
    `${API_BASE_URL}/api/documents/`,
    { method: 'GET' },
    'Loading documents'
  );
  return Array.isArray(data?.documents) ? data.documents : [];
}

/**
 * Ask a question against indexed PDF chunks via POST /api/chat/ask/.
 */
export async function askDocumentQuestion({ question, documentId = null, topK = 4 }) {
  const payload = {
    question: question.trim(),
    top_k: topK,
  };

  if (documentId !== null && documentId !== '') {
    payload.document_id = Number(documentId);
  }

  return requestJson(
    `${API_BASE_URL}/api/chat/ask/`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
    'Chat request'
  );
}

/**
 * Fetch 2 document-specific suggested questions plus the permanent summary chip.
 */
export async function fetchSuggestedQuestions(documentId = null) {
  const query =
    documentId !== null && documentId !== ''
      ? `?document_id=${encodeURIComponent(documentId)}`
      : '';

  return requestJson(
    `${API_BASE_URL}/api/chat/suggestions/${query}`,
    { method: 'GET' },
    'Loading suggestions'
  );
}

/**
 * Delete a document, its chunks, PDF file, and FAISS index entries via DELETE /api/documents/<id>/.
 */
export async function deleteDocument(documentId) {
  return requestJson(
    `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}/`,
    { method: 'DELETE' },
    'Delete document'
  );
}
