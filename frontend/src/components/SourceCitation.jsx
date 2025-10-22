import './SourceCitation.css'

function SourceCitation({ source }) {
  return (
    <div className="source-citation">
      <div className="source-header">
        <span className="source-document">{source.document_name}</span>
        <span className="source-page">Page {source.page_number}</span>
        <span className="source-score">
          Relevance: {(source.relevance_score * 100).toFixed(1)}%
        </span>
      </div>
      {source.section_heading && (
        <div className="source-section">
          Section: {source.section_heading}
        </div>
      )}
      <div className="source-snippet">
        {source.text_snippet}
      </div>
    </div>
  )
}

export default SourceCitation
