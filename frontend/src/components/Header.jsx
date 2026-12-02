import { useState } from 'react';
import { InfoIcon, LogoIcon } from './Icons';

function Header() {
  const [showInfo, setShowInfo] = useState(false);

  return (
    <header className="top-navbar">
      <div className="top-navbar-inner">
        <div className="brand-block">
          <div className="brand-logo">
            <LogoIcon className="brand-logo-svg" />
          </div>
          <div className="brand-copy">
            <h1 className="brand-title">AI Document Assistant</h1>
            <p className="brand-subtitle">
              Upload PDFs and ask questions using Retrieval-Augmented Generation (RAG)
            </p>
          </div>
        </div>

        <div className="header-actions">
          <div className="workspace-pill" role="status" aria-label="Local RAG Workspace active">
            <span className="status-dot" aria-hidden="true" />
            <span>Local RAG Workspace</span>
          </div>

          <div className="info-popover-wrapper">
            <button
              type="button"
              className="info-icon-btn"
              aria-label="Toggle workspace information"
              aria-expanded={showInfo}
              onClick={() => setShowInfo((prev) => !prev)}
            >
              <InfoIcon className="icon-sm" />
            </button>

            {showInfo && (
              <div className="info-popover" role="dialog" aria-label="Workspace details">
                <p className="info-popover-title">Local AI Stack</p>
                <p className="info-popover-text">
                  Powered by Django REST Framework, MySQL, PyMuPDF, FAISS vector
                  search, and local Ollama models (<code>nomic-embed-text</code>{' '}
                  &amp; <code>qwen3:1.7b</code>).
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}

export default Header;
