# DataLens

A local, source-grounded assistant for **pandas and scikit-learn documentation**, with conversational search, streamed answers and inspectable evidence. Python implements the RAG pipeline directly; FastAPI serves a lightweight browser interface. No paid inference API is required.

![DataLens conversation workspace](docs/interface.png)

## Features

- Organize, search, rename, export and delete browser-local conversations.
- Ask questions in English or French and follow up within a conversation.
- Watch real Ollama output arrive progressively, stop a response, and inspect source passages.
- Filter by library and compare semantic, BM25 and hybrid search.
- Reproduce a 50-question evaluation and compare retrieval and chunking strategies.

This is a portfolio project for a controlled documentation corpus, not a production-grade knowledge assistant. A citation identifies supplied evidence; it does not certify every claim.

## Architecture

~~~mermaid
flowchart LR
    A[25 allowlisted documentation pages] --> B[HTML extraction and provenance]
    B --> C[Sections and chunks]
    C --> D[Multilingual E5 + exact FAISS]
    C --> E[BM25]
    Q[Question and bounded conversation history] --> R[Standalone query and French translation]
    R --> D
    R --> E
    D --> F[Reciprocal rank fusion]
    E --> F
    F --> G[Section deduplication and evidence selection]
    G --> H[Bounded context + local Ollama]
    H --> I[Streaming chat and source cards]
~~~

The reference snapshot has 25 pages, 645 sections and 1,046 whitespace-window chunks. Raw pages, models and indexes stay outside Git. [Snapshot metadata](config/corpus_snapshot.json) records the download checksums; live documentation URLs can change when you rebuild.

## Install

Use Python 3.12 and [Ollama](https://ollama.com/). Run commands from the repository root. On Windows PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[retrieval,generation,web,dev]"
ollama pull qwen3.5:0.8b
~~~

For locked Python dependencies, install [uv](https://docs.astral.sh/uv/) and use **uv sync --frozen --all-extras** instead of the pip installation. The uv.lock file pins the resolver output; model weights are separate downloads. On macOS/Linux, use the equivalent executables under .venv/bin/.

Start Ollama, then build the corpus once:

~~~powershell
.\.venv\Scripts\rag-assistant.exe ingest
.\.venv\Scripts\rag-assistant.exe extract
.\.venv\Scripts\rag-assistant.exe chunk
.\.venv\Scripts\rag-assistant.exe embed
.\.venv\Scripts\rag-assistant.exe index
~~~

The embedding run downloads intfloat/multilingual-e5-small. Evidence selection downloads cross-encoder/ms-marco-MiniLM-L-6-v2 on first use and then reuses its cache. Allow several GB of disk space for Python and models. The reference machine has 8 GB RAM and a Ryzen 5 5500U CPU; no discrete GPU is required. First model loading is noticeably slower than subsequent questions.

## Open the app

~~~powershell
.\.venv\Scripts\rag-assistant.exe serve
~~~

Open **http://127.0.0.1:8000**. API documentation is at /api/docs. Use **serve --port 8001** if needed. Stop the server with Ctrl+C.

The server binds only to loopback. This single-user application has no account system and should not be exposed directly to the internet. It accepts one generation at a time. Stop interrupts the browser stream immediately; an ongoing loading, translation or selection operation may finish before the worker becomes available again.

History is browser-local and is not synchronized across devices. Clearing browser storage removes it; Export saves a JSON copy. Model output is rendered as text, code blocks and citation buttons without executing HTML. Errors and interrupted responses remain visibly distinct from completed answers.

CLI alternatives:

~~~powershell
.\.venv\Scripts\rag-assistant.exe search "How does a Pipeline prevent leakage?"
.\.venv\Scripts\rag-assistant.exe ask "How does a Pipeline prevent leakage?"
.\.venv\Scripts\rag-assistant.exe ask-session
~~~

## Configuration

[config/settings.toml](config/settings.toml) controls models, retrieval, context and output limits. [config/sources.toml](config/sources.toml) is the source allowlist.

- **Embeddings:** multilingual E5-small, required query/document prefixes, normalized vectors and exact inner-product FAISS search.
- **Retrieval:** up to 20 dense and 20 BM25 candidates fused by reciprocal rank with a constant of 60. Return up to five different parent sections. Library filters apply before final top-k selection.
- **Evidence selection:** a cross-encoder scores the retrieved passages against the English query. Up to three passages above the configured threshold enter generation. The default -3 cutoff is a relevance logit, not a probability or guarantee of answerability. The earlier LLM selector remains available with source_selector = "llm".
- **Generation:** Qwen3.5 0.8B through Ollama, thinking disabled, a 4,096-token context window, a 4,500-character evidence budget and at most 320 output tokens. Character and model-token budgets are different. Invalid citation labels are rejected; missing citations are flagged rather than fabricated.
- **Conversation:** the last two user questions support standalone rewriting. Previous assistant answers are not documentary evidence. The interface shows the resolved retrieval query.
- **Provenance:** manifest checksums reject stale chunks or embeddings. Changing the embedding model requires rebuilding embeddings and the index.

The reference fixed_tokens strategy retains its historical name but counts whitespace units, not model tokens. Long units can be truncated by the embedding model. The token_windows and structure strategies use tokenizer offsets and respect its input limit. Structural chunking prefers paragraph boundaries; oversized paragraphs or code blocks fall back to overlapping token windows.

## Evaluation

The dataset contains **50 questions: 40 answerable and 10 unsupported**, with a fixed 30-development/20-test split. It includes six French questions, API names, multi-source questions, methodology and unsupported prompts. Expected evidence is annotated at document level, not fully adjudicated at sentence level. This is an exploratory comparison, not a blind external benchmark.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\rag-assistant.exe evaluate --output-dir artifacts/evaluation/release
.\.venv\Scripts\rag-assistant.exe evaluate --split test --output-dir artifacts/evaluation/test
.\.venv\Scripts\python.exe scripts/compare_retrieval.py --rerank
.\.venv\Scripts\python.exe scripts/compare_chunking.py
~~~

The retrieval comparison runs dense, BM25, hybrid and optionally hybrid with reranking. French queries are used directly in retrieval-only comparisons; full RAG translates them, so those rankings and timings are not interchangeable. The structural experiment writes separate artifacts and leaves the reference index intact.

Measured retrieval results on the same 50 questions (only the 40 answerable questions enter retrieval denominators):

| Strategy | Expected document in top 5 | Mean document recall@5 | MRR |
| --- | ---: | ---: | ---: |
| Dense | 40/40 | 93.1% | 0.956 |
| BM25 | 38/40 | 90.1% | 0.843 |
| Hybrid | 40/40 | 95.1% | 0.946 |
| Hybrid + cross-encoder reranking | 39/40 | 94.3% | 0.917 |
| Structural token chunks + hybrid | 39/40 | 93.1% | 0.880 |

Hybrid remains the retrieval default. Candidate reranking and structural chunks did not improve these document-level results. Reranking all candidates and scoring the final five passages for evidence selection are different operations.

Full evaluation writes incremental results.jsonl, summary.json, an Excel-compatible CSV and a readable report. Completed rows survive interruption; a summary is emitted only after completion. Automatic checks distinguish retrieval, citation syntax, refusal and execution errors. They do **not** measure factual correctness or entailment.

The completed release run with Qwen3.5 0.8B produced:

| Check | Result |
| --- | ---: |
| Answerable questions with an expected document in top 5 | 40/40 |
| Answer-format checks, including expected refusals | 40/50 |
| Unsupported questions receiving an abstention | 10/10 |
| Answerable questions receiving an abstention | 8/40 |
| Execution errors | 0/50 |
| Median time per question, excluding initial embedding-model loading | 24.7 seconds |

The remaining two answers lacked valid citations. For example, q02 was answered in English despite a French question and omitted citations; q03 refused despite retrieval of an expected document. These failures remain visible in the [complete answer report](docs/evaluation_answers.md). [Machine-readable measurements](docs/evaluation.json) include the 30/20 split, settings, corpus and question hashes, and the Ollama model digest. Timing is indicative: development checks ran concurrently, and cold loading differed between experiments.

## Development and notebook

Reusable code lives in src/rag_assistant; the frontend is packaged under static/. There is no Node dependency or frontend build step. The [GitHub Actions template](config/github-actions-tests.yml) runs offline tests, JavaScript syntax checking and a Python wheel build without downloading model weights. To activate it, copy it to .github/workflows/tests.yml using a GitHub credential with workflow permission. Automated GitHub runs are not currently enabled.

The existing [experiment notebook](notebooks/rag_experiments.ipynb) preserves the original 15-question baseline and historical outputs. Its prose and saved results predate this release. It imports the reusable package; rerunning its evaluation cell now uses the expanded dataset. CLI reports are the current benchmark reference. The notebook was not rewritten during this release.

## Limits

Small local models can omit constraints, misuse citations, refuse answerable questions or answer unsupported ones. Relevance thresholds and refusal phrase detection are heuristics. Inspect the evidence and the generated-answer report, especially for compound questions. Conversation rewriting can change the intent of a follow-up.

The corpus covers a narrow documentation snapshot, not live facts, private policies or arbitrary uploaded files. Live URLs prevent byte-identical future downloads unless the original snapshot is retained. Dependency locking does not freeze external model tags or documentation releases.

Parent-context expansion, multi-query decomposition, semantic chunking, GraphRAG, OCR, multimodal retrieval and autonomous agents remain future experiments. They need their own evaluation rather than being added as labels.

Technical references: [Sentence Transformers retrieval and reranking](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html), [Ollama streaming](https://github.com/ollama/ollama/blob/main/docs/capabilities/streaming.mdx), [FAISS](https://github.com/facebookresearch/faiss), and [FastAPI responses](https://fastapi.tiangolo.com/advanced/custom-response/).
