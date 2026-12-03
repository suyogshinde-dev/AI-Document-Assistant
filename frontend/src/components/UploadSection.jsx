import { useRef, useState } from 'react';
import { deleteDocument, uploadPdfDocument } from '../services/api';
import ConfirmDialog from './ConfirmDialog';
import {
  DocumentIcon,
  FolderIcon,
  LayersIcon,
  RefreshIcon,
  TrashIcon,
  UploadBoxIcon,
  UploadCloudIcon,
} from './Icons';

const MAX_PDF_SIZE_MB = 10;
const MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024;

const STATUS_LABELS = {
  completed: 'Completed',
  no_text: 'No Text',
  failed: 'Failed',
  processing: 'Processing',
  pending: 'Pending',
};

function formatFileSize(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function validateSelectedPdf(file) {
  if (!file) {
    return 'Please choose a PDF file first.';
  }

  const hasPdfExtension = file.name.toLowerCase().endsWith('.pdf');
  const hasInvalidMime =
    file.type && file.type !== 'application/pdf' && file.type !== 'application/x-pdf';

  if (!hasPdfExtension || hasInvalidMime) {
    return 'Only PDF files (.pdf) are allowed.';
  }

  if (file.size === 0) {
    return 'The selected PDF file is empty.';
  }

  if (file.size > MAX_PDF_SIZE_BYTES) {
    return `File size must not exceed ${MAX_PDF_SIZE_MB} MB.`;
  }

  return '';
}

function UploadSection({
  documents = [],
  selectedDocumentId = '',
  onSelectDocument,
  isLoadingDocuments = false,
  documentsError = '',
  onRefreshDocuments,
  onDocumentUploaded,
  onDocumentDeleted,
}) {
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [title, setTitle] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [docToDelete, setDocToDelete] = useState(null);
  const [deletingDocumentId, setDeletingDocumentId] = useState(null);

  function handleFileSelection(file) {
    if (!file) {
      return;
    }

    const validationError = validateSelectedPdf(file);
    if (validationError) {
      setSelectedFile(null);
      setFeedback({ type: 'error', message: validationError });
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
      return;
    }

    setSelectedFile(file);
    setFeedback(null);
  }

  function handleInputChange(event) {
    const file = event.target.files?.[0];
    handleFileSelection(file);
  }

  function handleDragOver(event) {
    event.preventDefault();
    if (!isUploading) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event) {
    event.preventDefault();
    setIsDragging(false);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    if (isUploading) {
      return;
    }
    const file = event.dataTransfer.files?.[0];
    handleFileSelection(file);
  }

  async function handleUpload(event) {
    event.preventDefault();

    const validationError = validateSelectedPdf(selectedFile);
    if (validationError) {
      setFeedback({ type: 'error', message: validationError });
      return;
    }

    setIsUploading(true);
    setFeedback(null);

    try {
      const result = await uploadPdfDocument(selectedFile, title);
      const uploadedDoc = result.document;

      if (uploadedDoc && onDocumentUploaded) {
        onDocumentUploaded(uploadedDoc);
      }

      const isNoText = uploadedDoc?.status === 'no_text';
      setFeedback({
        type: isNoText ? 'warning' : 'success',
        message:
          result.message || 'PDF uploaded and processed successfully.',
      });

      setSelectedFile(null);
      setTitle('');
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    } catch (error) {
      setFeedback({
        type: 'error',
        message: error.message || 'Failed to upload PDF.',
      });
    } finally {
      setIsUploading(false);
    }
  }

  async function handleConfirmDelete() {
    if (!docToDelete || deletingDocumentId !== null) {
      return;
    }

    const targetDoc = docToDelete;
    setDeletingDocumentId(targetDoc.id);
    setFeedback(null);

    try {
      const result = await deleteDocument(targetDoc.id);
      if (onDocumentDeleted) {
        await onDocumentDeleted(targetDoc.id);
      }
      setDocToDelete(null);
      setFeedback({
        type: 'success',
        message:
          result?.message || `Document '${targetDoc.title}' deleted successfully.`,
      });
    } catch (error) {
      setDocToDelete(null);
      setFeedback({
        type: 'error',
        message: error.message || 'Failed to delete document.',
      });
    } finally {
      setDeletingDocumentId(null);
    }
  }

  return (
    <aside className="panel-card upload-panel" aria-labelledby="upload-heading">
      <div className="panel-header-row">
        <div className="panel-icon-badge">
          <UploadBoxIcon className="icon-md" />
        </div>
        <div className="panel-header">
          <h2 id="upload-heading" className="panel-title">
            PDF Document Upload
          </h2>
          <p className="panel-subtitle">
            Upload your PDF documents to enable intelligent question answering.
          </p>
        </div>
      </div>

      <form className="upload-form" onSubmit={handleUpload}>
        <div
          className={`upload-dropzone${isDragging ? ' is-dragging' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <span className="upload-cloud-circle" aria-hidden="true">
            <UploadCloudIcon className="icon-lg" />
          </span>

          <p className="upload-dropzone-title">
            {selectedFile ? selectedFile.name : 'Drag and drop your PDF here'}
          </p>

          <p className="upload-or-label">
            {selectedFile
              ? `Ready (${formatFileSize(selectedFile.size)})`
              : 'or'}
          </p>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="visually-hidden-input"
            aria-label="Choose PDF file"
            onChange={handleInputChange}
            disabled={isUploading}
          />

          <button
            type="button"
            className="btn-select-file"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
          >
            <FolderIcon className="icon-sm" />
            <span>{selectedFile ? 'Change PDF File' : 'Select PDF File'}</span>
          </button>

          <p className="upload-dropzone-hint">
            Max file size: {MAX_PDF_SIZE_MB} MB &bull; PDF only
          </p>
        </div>

        <div className="divider-with-text" aria-hidden="true">
          <span>or</span>
        </div>

        <div className="field-group">
          <label htmlFor="document-title-input" className="field-label">
            Document Title <span className="field-label-muted">(Optional)</span>
          </label>
          <input
            id="document-title-input"
            type="text"
            className="text-input"
            placeholder="Enter a custom title..."
            value={title}
            onChange={(event) => setTitle(event.target.value)}
            maxLength={255}
            disabled={isUploading}
          />
        </div>

        <button
          type="submit"
          className="btn-primary btn-full"
          disabled={!selectedFile || isUploading}
        >
          {isUploading ? (
            <span className="btn-loading-content">
              <span className="spinner" aria-hidden="true" />
              <span>Uploading &amp; Extracting...</span>
            </span>
          ) : (
            <span className="btn-loading-content">
              <UploadBoxIcon className="icon-sm" />
              <span>Upload PDF</span>
            </span>
          )}
        </button>
      </form>

      {feedback && (
        <div
          className={`status-alert status-alert-${feedback.type}`}
          role="status"
          aria-live="polite"
        >
          {feedback.message}
        </div>
      )}

      <div className="documents-section">
        <div className="documents-section-header">
          <div className="documents-heading-group">
            <DocumentIcon className="icon-sm documents-heading-icon" />
            <h3 className="documents-heading">Your Documents</h3>
          </div>
          <button
            type="button"
            className="btn-refresh"
            onClick={() => onRefreshDocuments?.()}
            disabled={isLoadingDocuments || deletingDocumentId !== null}
            aria-label="Refresh uploaded documents list"
          >
            <RefreshIcon
              className={`icon-xs${isLoadingDocuments ? ' is-spinning' : ''}`}
            />
            <span>Refresh</span>
          </button>
        </div>

        {isLoadingDocuments && documents.length === 0 ? (
          <p className="empty-state-text">Loading your documents...</p>
        ) : documentsError ? (
          <div className="status-alert status-alert-error" role="alert">
            {documentsError}
          </div>
        ) : documents.length === 0 ? (
          <div className="documents-empty-box">
            <p className="empty-state-text">
              No documents uploaded yet. Upload a PDF above to get started.
            </p>
          </div>
        ) : (
          <ul className="document-list">
            {documents.map((doc) => {
              const isSelected = String(doc.id) === String(selectedDocumentId);
              const isDeletingThis = deletingDocumentId === doc.id;
              const statusLabel = STATUS_LABELS[doc.status] || doc.status;

              return (
                <li key={doc.id}>
                  <div
                    className={`document-item${isSelected ? ' is-selected' : ''}`}
                  >
                    <button
                      type="button"
                      className="document-select-area"
                      onClick={() => onSelectDocument?.(String(doc.id))}
                      aria-pressed={isSelected}
                      disabled={isDeletingThis}
                    >
                      <span className="pdf-file-badge" aria-hidden="true">
                        PDF
                      </span>

                      <div className="document-item-body">
                        <div className="document-item-header">
                          <span className="document-item-title">{doc.title}</span>
                          <span
                            className={`doc-status-badge doc-status-${doc.status}`}
                          >
                            {statusLabel}
                          </span>
                        </div>

                        <div className="document-item-meta">
                          <span className="meta-stat">
                            <DocumentIcon className="icon-xs" />
                            <span>Pages: {doc.page_count}</span>
                          </span>
                          <span className="meta-stat">
                            <LayersIcon className="icon-xs" />
                            <span>Chunks: {doc.chunk_count}</span>
                          </span>
                        </div>

                        {doc.error_message && (
                          <p className="document-item-note">{doc.error_message}</p>
                        )}
                      </div>
                    </button>

                    <button
                      type="button"
                      className="btn-delete-doc"
                      onClick={() => setDocToDelete(doc)}
                      disabled={deletingDocumentId !== null}
                      aria-label={`Delete ${doc.title}`}
                      title={`Delete ${doc.title}`}
                    >
                      {isDeletingThis ? (
                        <span className="spinner spinner-danger" aria-hidden="true" />
                      ) : (
                        <TrashIcon className="icon-xs" />
                      )}
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <ConfirmDialog
        isOpen={Boolean(docToDelete)}
        title="Delete Document?"
        message={
          docToDelete
            ? `Are you sure you want to delete "${docToDelete.title}"? This will permanently remove the PDF file, its extracted chunks, and its FAISS search index entries.`
            : ''
        }
        confirmLabel="Delete Document"
        isConfirming={deletingDocumentId !== null}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDocToDelete(null)}
      />
    </aside>
  );
}

export default UploadSection;
