-- docker exec -it rag-postgres psql -U rag_user -d rag_db
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE document_chunks (
    id UUID PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(384)
);

ALTER TABLE document_chunks
ADD COLUMN document_id UUID,
ADD COLUMN source TEXT,
ADD COLUMN chunk_index INTEGER;

-- Metadata filtering columns (Lesson 13).
-- Existing rows keep NULL until they are re-ingested or backfilled.
ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS tenant_id TEXT,
ADD COLUMN IF NOT EXISTS document_type VARCHAR(50),
ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;

-- Speed up tenant-scoped queries, which are the common multi-tenant case.
CREATE INDEX IF NOT EXISTS document_chunks_tenant_id_idx
ON document_chunks (tenant_id);

-- Parent-child retrieval columns (Lesson 15).
-- Parents hold wide context without an embedding; children are embedded and
-- point at their parent through parent_id.
ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS parent_id UUID REFERENCES document_chunks(id),
ADD COLUMN IF NOT EXISTS chunk_type VARCHAR(20);

CREATE INDEX IF NOT EXISTS document_chunks_parent_id_idx
ON document_chunks (parent_id);

CREATE INDEX IF NOT EXISTS document_chunks_chunk_type_idx
ON document_chunks (chunk_type);

-- Contextual retrieval columns (Lesson 16).
-- Children store the LLM-written context followed by the original chunk;
-- embeddings are generated from this contextualized text. Parent rows keep
-- contextualized_content NULL because they are never embedded.
ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS contextualized_content TEXT;

-- Keyword search now matches against the original and contextualized text,
-- so index the same combined expression used by the query.
CREATE INDEX IF NOT EXISTS document_chunks_contextualized_fts_idx
ON document_chunks
USING GIN (
    to_tsvector(
        'english',
        COALESCE(contextualized_content, '') || ' ' || content
    )
);


\d document_chunks
SELECT id, content
FROM document_chunks;
SELECT id, embedding
FROM document_chunks
LIMIT 1;

SELECT
    content,
    embedding <=> %s AS distance
FROM document_chunks
ORDER BY embedding <=> %s
LIMIT 3;

-- For Keyword search, create a GIN index on the content column to speed up full-text search queries.
CREATE INDEX IF NOT EXISTS document_chunks_content_fts_idx
ON document_chunks
USING GIN (
    to_tsvector('english', content)
);