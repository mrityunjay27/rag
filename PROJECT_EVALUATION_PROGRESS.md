# RAG Project - Evaluation Progress Report

## Overview

This document tracks the progress of the RAG (Retrieval-Augmented Generation) project, focusing on the evaluation framework built so far. It covers the architecture, concepts implemented, and how different evaluation metrics work together.

## Project Architecture So Far

The RAG system follows a standard pipeline:

```text
RAG SYSTEM
    │
    ├──────────────┬─────────────────┐
    │              │                 │
    ↓              ↓                 ↓
  RETRIEVAL    EVALUATION        GENERATION
    │              │                 │
    ↓              ↓                 ↓
Hybrid + Rerank   Metrics           LLM Answer
```

### 1. Retrieval Layer (`app/retrieval/`)

Organized into three packages by concern. Tests live next to the code they cover (`test_*.py` inside each package).

**`query_transformer/`** — transform the query before retrieval
- **`query_rewriting.py`**: `rewrite_query(query, conversation_history=None)` uses Groq to produce a clear, standalone query; resolves ambiguous references (e.g. "it") from conversation history
- **`multi_query_retrieval.py`**: `generate_query_variations()` produces 3 unique variations; `multi_query_search()` runs hybrid search per query, fuses with multi-list RRF, then reranks (opt-in, commented in `rag.py`)
- **`step_back_prompting.py`**: `generate_step_back_query()` produces a broader question; `step_back_search()` retrieves with both the original and broader query, fuses with RRF, then reranks (opt-in, commented in `rag.py`)

**`search/`** — retrieve and filter **child** chunks
- **`filters.py`**: `build_metadata_filters(source, tenant_id, document_type)` returns parameterized `WHERE` conditions shared by both search branches
- **`vector_search.py`**: pgvector cosine similarity search over children (`chunk_type = 'child'`); supports metadata filters, similarity threshold, top_k; returns `(id, content, source, chunk_index, parent_id, similarity)`
- **`keyword_search.py`**: Postgres full-text search over children (`chunk_type = 'child'`), ranked with `ts_rank_cd`, backed by the GIN index; applies the same metadata filters; returns `(id, content, source, chunk_index, parent_id, score)`
- **`hybrid_search.py`**: fuses vector + keyword with RRF (`k = 60`), deduplicating by **child id**; `reciprocal_rank_fusion_many()` generalizes this to N ranked lists (used by multi-query/step-back); returns `(chunk, rrf_score)` pairs

**`rerank/`** — reorder child candidates
- **`reranker.py`**: cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores `(query, child)` pairs, sorts descending, trims to `top_k`; returns `(id, content, source, chunk_index, parent_id, rerank_score)`

**`parent_retrieval.py`** — expand winning children into their parent sections
- `fetch_parent_chunks(reranked_results, ...)` deduplicates parent ids in rerank order, re-applies metadata filters, and returns `(id, source, chunk_index, content)`

**Current end-to-end retrieval pipeline (`app/rag.py`):**

```text
Query Rewrite → Metadata Filter (children) → Hybrid Search (vector + keyword, RRF on child ids)
→ Reranking (children) → Parent Fetch → Context Builder (parents) → LLM
```

> **Status:** Query rewriting, metadata filtering, hybrid search, reranking, and parent-child expansion are integrated into `app/rag.py`. The rewritten query is used for child retrieval and reranking; the original query is used for generation. The LLM receives deduplicated parent sections, and citations resolve to parent file + parent chunk index. Multi-query retrieval and step-back prompting are implemented and smoke-tested but **not active** — their integration is commented out in `rag.py`. The evaluation runner still uses vector-only `vector_search` over child chunks, so the full parent-child pipeline is not yet measured. Hybrid fusion is also not capped to `top_k` before reranking (it can return up to `2 * top_k` candidates).

### 1.1 Metadata Filtering

Filtering happens in the SQL `WHERE` clause, before ranking, so disallowed rows never enter the candidate set.

- **Columns added** (`pgvecor_setup.sql`): `tenant_id TEXT`, `document_type VARCHAR(50)`, `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`, plus a `tenant_id` btree index.
- **Supported filters:** `source`, `tenant_id` (free text), `document_type` — applied consistently in vector and keyword search.
- **Isolation:** a tenant query returns only that tenant's chunks; other tenants' rows are excluded at the database level, not after ranking.
- **Threading:** `rag.ask → hybrid_search → vector_search / keyword_search` all forward the filters, so reranking only ever sees permitted chunks.
- **Security:** in production, `tenant_id` must come from authenticated server-side identity, never from an untrusted request parameter.

```text
User Query → SQL WHERE tenant_id = :tenant + vector/keyword ranking → Top-K
```

### 1.2 Parent-Child Retrieval

Embedded children are used for search, but the LLM receives the wider parent section that contains the winning children.

```text
Ingestion:  Document → Parent sections (~500 words, no embedding)
                         └→ Child chunks (~100 words, embedded, parent_id set)

Query:      Hybrid Search (children) → RRF (by child id) → Rerank (children)
            → fetch winning parents → Context Builder (parents) → LLM
```

- **Schema** (`pgvecor_setup.sql`): `document_chunks` gained `parent_id UUID REFERENCES document_chunks(id)` and `chunk_type VARCHAR(20)` (`parent` / `child`), plus indexes on both.
- **Chunking** (`app/ingestion/chunker.py`): `create_parent_child_chunks(text, parent_size=500, child_size=100)` groups paragraphs into parent sections, then splits each parent into word-based children. Children are the embedded units; parents are stored without an embedding.
- **Ingestion** (`app/ingestion/store.py`): writes each parent first, then its children with `parent_id` pointing at the parent; all rows share one `document_id` and the same `source`, `tenant_id`, and `document_type`.
- **Child-only search**: `vector_search` and `keyword_search` add `chunk_type = 'child'`; both return `(id, content, source, chunk_index, parent_id, score)`.
- **RRF key**: `reciprocal_rank_fusion_many` deduplicates by child `id`, so distinct children of one parent remain separate candidates until reranking.
- **Reranker**: scores child content and preserves `parent_id` in its output tuples.
- **Parent fetch** (`app/retrieval/parent_retrieval.py`): `fetch_parent_chunks()` deduplicates parent ids in rerank order, re-applies `source` / `tenant_id` / `document_type`, and returns `(id, source, chunk_index, content)`.
- **Context + citations**: `build_context` formats parent chunks (`Parent Chunk: N`); `resolve_citations` maps `[Source N]` back to the parent file and parent chunk index.
- **Trade-off**: parent context improves completeness but costs more tokens; multiple children can map to the same parent, so parents are deduplicated before the context is built.

<details>
<summary>Re-ingest after the schema change</summary>

```bash
docker exec -it rag-postgres psql -U rag_user -d rag_db -c "TRUNCATE TABLE document_chunks CASCADE;"

python store_document.py --file data/documents/authentication.md \
  --tenant_id 11111111-1111-1111-1111-111111111111 \
  --document_type authentication

docker exec -it rag-postgres psql -U rag_user -d rag_db -c \
  "SELECT chunk_type, count(*) AS rows, count(embedding) AS embeddings
   FROM document_chunks GROUP BY chunk_type ORDER BY chunk_type;"
```

Parent rows should show `embeddings = 0`; each child row has one embedding. Exact counts depend on document length and the parent/child word sizes.

</details>

### 2. Embeddings Layer (`app/embeddings/`)
- **`embedder.py`**: Generates embeddings using SentenceTransformer
  - Model: `all-MiniLM-L6-v2` (lightweight, efficient)

### 3. Database Layer (`app/db/`)
- **`database.py`**: PostgreSQL connection with pgvector extension
- **`pgvecor_setup.sql`**: Database schema definition
- **`document_chunks` table**: Stores parent and child chunks. Children carry embeddings; parents carry no embedding and are linked through `parent_id` (`chunk_type` = `parent` / `child`). Metadata: `source`, `chunk_index`, `tenant_id`, `document_type`, `created_at`

### 4. Data Ingestion (`app/ingestion/`)
- **`chunker.py`**: Chunking logic, including `create_parent_child_chunks()` for parent sections + embedded child chunks
- **`loader.py`**: Document loading utilities
- **`store.py`**: Loads, builds parent/child chunks, embeds only children, and stores both with metadata (`tenant_id`, `document_type`); also exposes an argparse `main()`
- **`embed_chunks.py`**: Debug script that prints chunk embeddings
- **`store_document.py`** (repo root): Thin CLI wrapper around `app.ingestion.store.main`

### 5. Generation Layer (`app/generation/`)
- **`context_builder.py`**: Formats fetched parent chunks as numbered `[Source N]` blocks
- **`generator.py`**: LLM-based answer generation using retrieved context (Groq)
  - Model: `openai/gpt-oss-120b`
  - Prompts LLM with query + context to produce grounded answers

### 6. Evaluation Layer (`app/evaluation/`)
The evaluation module is organized into modular metric files. Each retrieval metric is isolated in its own file, and LLM-judge based metrics are also modular.

## Evaluation Concepts & Implementation

### RETRIEVAL EVALUATION

These metrics assess whether we retrieved the right context from the retrieval pipeline.

#### 1. Recall@K (`recall.py`)
**What it means:** Did we retrieve the relevant evidence within the top K results?

**Question:** "Did we find the needed evidence?"

**How it works:** Binary (1 or 0) - returns 1 if the expected evidence appears in any of the top K retrieved chunks (case-insensitive substring match).

**Formula:** `Recall@K = 1 if relevant chunk is in top K, else 0`

**Example:**
- Relevant chunk is at rank 3
- K=3: Recall@3 = 1 (found)
- K=2: Recall@2 = 0 (not found)

**Goal:** Don't miss important information.

#### 2. Precision@K (`precision.py`)
**What it means:** Of the K chunks we retrieved, how many were actually relevant?

**Question:** "How much of what we retrieved is relevant?"

**How it works:** Fraction of retrieved chunks that contain the expected evidence (substring match).

**Formula:** `Precision@K = (number of relevant chunks in top K) / K`

**Example:**
- Top 3 chunks: [relevant, irrelevant, irrelevant] → Precision@3 = 1/3 = 33.3%

**Goal:** Don't send too much irrelevant context to the LLM.

#### 3. Mean Reciprocal Rank (MRR) - Reciprocal Rank (`reciprocal_rank.py`)
**What it means:** How high did the first relevant result appear in the ranking?

**Question:** "How high did relevant evidence rank?"

**How it works:** Returns 1/rank of the first relevant chunk found (1-based indexing).

**Formula:** `RR = 1 / (position of first relevant chunk)`, MRR is averaged across queries.

**Example:**
- First relevant at rank 1 → RR = 1.0
- First relevant at rank 2 → RR = 0.5
- First relevant at rank 3 → RR = 0.33
- Not found → RR = 0.0

**Goal:** Get relevant information as high as possible in the ranking.

### CONTEXT EVALUATION

#### 4. Context Relevance (`context_relevance.py` + `context_relevance_metric.py`)
**What it means:** Is the retrieved context actually useful for answering the question (beyond just containing matching text)?

**Question:** "Is the context useful for the query?"

**How it works:** LLM-as-a-judge using Groq API.
- **Judge model:** `openai/gpt-oss-120b` (via Groq)
- **Input:** Query + Retrieved Chunk
- **Output:** Binary YES/NO (case-normalized)
- **Temperature:** 0 for deterministic evaluation

**Why this matters:** Embedding similarity can be high but the chunk might not be semantically useful for answering the specific question.

**Implementation:**
- `context_relevance.py`: Core LLM judge function (`evaluate_context_relevance(query, context)`)
- `context_relevance_metric.py`: Applies judge to all retrieved chunks and computes percentage of relevant chunks

**Formula:** `Context Relevance@K = (number of relevant chunks in top K) / K`

**Goal:** Evaluate the quality/usefulness of retrieved context.

### GENERATION EVALUATION

#### 5. Faithfulness (`faithfulness.py`)
**What it means:** Is the generated answer supported by the retrieved context?

**Question:** "Is the answer supported by the context?"

**How it works:** LLM-as-a-judge comparing context vs generated answer.
- **Judge model:** `openai/gpt-oss-120b` (via Groq)
- **Input:** Context + Generated Answer
- **Output:** Binary YES/NO
- Returns YES only if the answer contains no factual claims unsupported by the context

**Example:**
- Context: "Refresh tokens obtain a new access token."
- Answer: "Refresh tokens obtain a new access token." → Faithful (YES)
- Answer: "Refresh tokens expire after 30 days." → Not faithful (NO - not stated in context)

**Goal:** Detect unsupported claims/hallucinations.

#### 6. Answer Correctness (`answer_correctness.py`)
**What it means:** Is the final answer actually correct from the user's perspective?

**Question:** "Is the answer actually correct?"

**How it works:** LLM-as-a-judge comparing Question + Expected Answer + Generated Answer.
- **Judge model:** `openai/gpt-oss-120b` (via Groq)
- **Input:** Question + Expected Answer + Generated Answer
- **Output:** Binary YES/NO
- Evaluates semantic correctness, not exact string matching

**Goal:** Evaluate the final answer's correctness.

## How It All Fits Together

```text
                         RAG Pipeline
                              │
                 ┌────────────┴────────────┐
                 │                         │
            RETRIEVAL                GENERATION
                 │                         │
          ┌──────┼──────┐             ┌────┴─────┐
          ↓      ↓      ↓             ↓          ↓
       Recall Precision MRR      Faithfulness Correctness
          │      │      │             │          │
          └──────┼──────┘             └──────────┘
                 ↓                         ↑
          Context Relevance               │
                 │                        │
                 └──── Retrieved Context ─┘
```

**Metric Categorization:**

| Metric | Evaluates | Core Question |
|---|---|---|
| Recall@K | Retrieval (completeness) | Did we find the needed evidence? |
| Precision@K | Retrieval (precision) | How much retrieved content is relevant? |
| MRR/RR | Ranking quality | How high did relevant evidence rank? |
| Context Relevance | Retrieved context utility | Is the context useful for the query? |
| Faithfulness | Generation groundedness | Is the answer supported by the context? |
| Answer Correctness | Final output quality | Is the answer actually correct? |

## File Structure

```text
app/evaluation/
├── __init__.py
├── __pycache__/
├── answer_correctness.py      # LLM judge for answer correctness
├── context_relevance.py       # LLM judge for chunk relevance
├── context_relevance_metric.py # Metric computation using LLM judge
├── dataset.py                # Evaluation dataset
├── faithfulness.py           # LLM judge for faithfulness
├── precision.py              # Precision@K calculation
├── recall.py                 # Recall@K calculation
├── reciprocal_rank.py        # Reciprocal Rank calculation
└── test_retrieval.py          # Main retrieval evaluation runner
```

## Running Evaluations

### Retrieval Evaluation
```bash
cd /Users/mrityunjay/Workspace/RAG\ Projects/rag
python app/evaluation/test_retrieval.py
```

This runs retrieval evaluation for k=[1, 2], computing:
- Recall@K (per query + overall)
- Precision@K (per query + overall)
- Reciprocal Rank (per query + MRR@K overall)
- Context Relevance@K (per query via LLM judge + overall percentage)

> **Note:** The evaluation runner still uses vector-only `vector_search` over child chunks. Hybrid search, reranking, and parent expansion are integrated into `app/rag.py` but not yet part of the evaluation comparison.

### Reranker Smoke Test
```bash
python -m app.retrieval.rerank.test_reranker
```
Prints the hybrid RRF ranking first, then the reranked child results and cross-encoder scores.

### Parent-Child Retrieval Smoke Test
```bash
python -m app.retrieval.test_parent_retrieval
```
Runs hybrid search + reranking on child chunks, then fetches and prints the deduplicated parent chunks that would be sent to the LLM.

### Metadata Filtering Smoke Test
```bash
python -m app.retrieval.search.test_metadata_filter
```
Prints unfiltered results, results filtered to a matching `source`, and results for a non-matching `source` (expects none).

### Query Rewriting Smoke Test
```bash
python -m app.retrieval.query_transformer.test_query_rewriting
```
Rewrites an ambiguous query using conversation history, then compares retrieval for the original vs. rewritten query.

### Multi-Query Retrieval Smoke Test
```bash
python -m app.retrieval.query_transformer.test_multi_query_retrieval
```
Generates 3 query variations, retrieves per variation, fuses with RRF, and prints the reranked results.

### Step-Back Prompting Smoke Test
```bash
python -m app.retrieval.query_transformer.test_step_back_prompting
```
Generates a broader question, retrieves with both the original and broader query, and prints the fused reranked results.

### Ingest a Document
```bash
python store_document.py --file data/documents/authentication.md \
  --tenant_id 11111111-1111-1111-1111-111111111111 \
  --document_type authentication
```
Both `--tenant-id`/`--tenant_id` and `--document-type`/`--document_type` are accepted. `tenant_id` is free text; `document_type` is capped at 50 characters. Ingestion now writes parent sections first (no embedding) and then their embedded children, all sharing one `document_id`.

## Key Learnings

1. **Separation of Concerns**: Each metric is in its own module (recall, precision, reciprocal_rank) for better maintainability and reusability.

2. **Retrieval vs Generation**: 
- Retrieval-focused (Recall/Precision/MRR/Context Relevance) validate if we retrieve good context
- Generation-focused (Faithfulness/Correctness) validate if the LLM uses and answers correctly

3. **LLM-as-a-Judge**: Context Relevance, Faithfulness, and Answer Correctness leverage LLMs for nuanced semantic judgments beyond exact matching.

4. **Position Matters**: MRR emphasizes ranking - getting the right answer first is critical.

5. **Trade-offs**: Higher K improves Recall but typically reduces Precision; balance based on context window limits and noise tolerance.

6. **Grounding is Key**: Faithfulness ensures answers don't hallucinate beyond retrieved context.
