import { useCallback, useEffect, useState } from 'react';
import Header from './components/Header';
import UploadSection from './components/UploadSection';
import ChatSection from './components/ChatSection';
import { fetchDocuments } from './services/api';
import './styles/app.css';

function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState('');
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true);
  const [documentsError, setDocumentsError] = useState('');

  const loadDocuments = useCallback(async () => {
    setIsLoadingDocuments(true);
    setDocumentsError('');

    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      setSelectedDocumentId((currentId) => {
        if (currentId && docs.some((doc) => String(doc.id) === currentId)) {
          return currentId;
        }
        const firstReadyDoc = docs.find((doc) => doc.status === 'completed');
        return firstReadyDoc ? String(firstReadyDoc.id) : '';
      });
    } catch (error) {
      setDocumentsError(error.message || 'Unable to load uploaded documents.');
    } finally {
      setIsLoadingDocuments(false);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  function handleDocumentUploaded(newDocument) {
    if (!newDocument) {
      return;
    }

    setDocuments((prev) => [
      newDocument,
      ...prev.filter((item) => item.id !== newDocument.id),
    ]);
    setDocumentsError('');

    if (newDocument.status === 'completed') {
      setSelectedDocumentId(String(newDocument.id));
    }
  }

  return (
    <div className="app-shell">
      <Header />
      <main className="dashboard-container">
        <div className="dashboard-grid">
          <UploadSection
            documents={documents}
            selectedDocumentId={selectedDocumentId}
            onSelectDocument={setSelectedDocumentId}
            isLoadingDocuments={isLoadingDocuments}
            documentsError={documentsError}
            onRefreshDocuments={loadDocuments}
            onDocumentUploaded={handleDocumentUploaded}
          />
          <ChatSection
            documents={documents}
            selectedDocumentId={selectedDocumentId}
            onSelectDocument={setSelectedDocumentId}
            isLoadingDocuments={isLoadingDocuments}
          />
        </div>
      </main>
    </div>
  );
}

export default App;
