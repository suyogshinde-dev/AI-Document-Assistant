import { useState } from 'react';
import { ChevronDownIcon, DocumentIcon, ListIcon } from './Icons';

const EXCERPT_PREVIEW_LIMIT = 170;

function SourceItem({ source, messageId }) {
  const fullText = source.text || '';
  const isLong = fullText.length > EXCERPT_PREVIEW_LIMIT;
  const [isExpanded, setIsExpanded] = useState(false);

  const displayedText =
    isLong && !isExpanded
      ? `${fullText.slice(0, EXCERPT_PREVIEW_LIMIT).trimEnd()}...`
      : fullText;

  return (
    <li className="citation-item">
      <button
        type="button"
        className="citation-toggle-btn"
        onClick={() => isLong && setIsExpanded((prev) => !prev)}
        aria-expanded={isLong ? isExpanded : undefined}
        aria-controls={`${messageId}-excerpt-${source.chunk_id}`}
        disabled={!isLong}
      >
        <div className="citation-title-group">
          <span className="citation-doc-icon">
            <DocumentIcon className="icon-xs" />
          </span>
          <span className="citation-title">{source.document_title}</span>
          <span className="citation-separator">&mdash;</span>
          <span className="citation-page">Page {source.page_number}</span>
        </div>

        {isLong && (
          <span
            className={`citation-chevron${isExpanded ? ' is-expanded' : ''}`}
            aria-label={isExpanded ? 'Collapse excerpt' : 'Expand excerpt'}
          >
            <ChevronDownIcon className="icon-xs" />
          </span>
        )}
      </button>

      {fullText && (
        <p
          id={`${messageId}-excerpt-${source.chunk_id}`}
          className="citation-text"
        >
          {displayedText}
        </p>
      )}
    </li>
  );
}

function SourceCitations({ sources, messageId }) {
  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="citations-box">
      <div className="citations-header-row">
        <ListIcon className="icon-xs" />
        <p className="citations-heading">Sources ({sources.length})</p>
      </div>
      <ul className="citations-list">
        {sources.map((source) => (
          <SourceItem
            key={`${messageId}-chunk-${source.chunk_id}`}
            source={source}
            messageId={messageId}
          />
        ))}
      </ul>
    </div>
  );
}

export default SourceCitations;
