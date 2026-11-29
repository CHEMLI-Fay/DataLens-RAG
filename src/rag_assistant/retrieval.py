"""FAISS index creation and source-attributed vector retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rag_assistant.config import EmbeddingSettings, RetrievalSettings
from rag_assistant.embeddings import embed_query


@dataclass
class RetrievalData:
    """Index and source metadata retained for the lifetime of a session."""

    index: Any
    chunk_ids: np.ndarray
    chunks_by_id: dict[str, dict[str, Any]]
    lexical: Any = None
    embedding_model_name: str | None = None


def load_retrieval_data(
    chunks_file: Path, embedding_file: Path, index_file: Path
) -> RetrievalData:
    """Load retrieval artifacts once without decompressing unused vectors."""
    embedding_manifest_path = embedding_file.parent / "manifest.json"
    embedding_manifest = (
        json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
        if embedding_manifest_path.exists()
        else {}
    )
    expected = embedding_manifest.get("input_sha256")
    if expected and hashlib.sha256(chunks_file.read_bytes()).hexdigest() != expected:
        raise ValueError(
            "Chunks changed since embedding. Rebuild embeddings and the FAISS index."
        )
    index_manifest_path = index_file.parent / "manifest.json"
    if index_manifest_path.exists():
        index_manifest = json.loads(index_manifest_path.read_text(encoding="utf-8"))
        expected = index_manifest.get("embedding_artifact_sha256")
        if (
            expected
            and hashlib.sha256(embedding_file.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                "Embeddings changed since indexing. Rebuild the FAISS index."
            )
    with np.load(embedding_file, allow_pickle=False) as artifact:
        chunk_ids = artifact["chunk_ids"].copy()
    chunks_by_id = _load_chunks_by_id(chunks_file)
    index = _load_faiss().read_index(str(index_file))
    if chunk_ids.ndim != 1 or index.ntotal != len(chunk_ids) or not index.ntotal:
        raise ValueError(
            "The FAISS index and chunk identifiers must have matching non-zero counts."
        )
    if any(str(identifier) not in chunks_by_id for identifier in chunk_ids):
        raise ValueError("Some indexed chunks are missing from the source metadata.")
    return RetrievalData(
        index,
        chunk_ids,
        chunks_by_id,
        embedding_model_name=embedding_manifest.get("model_name"),
    )


def build_faiss_index(embedding_file: Path, output_directory: Path) -> dict[str, Any]:
    """Build an exact inner-product index from normalized chunk embeddings."""
    faiss = _load_faiss()
    vectors, chunk_ids = _load_embedding_artifact(embedding_file)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output_directory.mkdir(parents=True, exist_ok=True)
    index_path = output_directory / "chunks.index"
    faiss.write_index(index, str(index_path))
    manifest = {
        "index_type": "IndexFlatIP",
        "embedding_dimension": int(vectors.shape[1]),
        "vector_count": int(vectors.shape[0]),
        "embedding_artifact": str(embedding_file),
        "embedding_artifact_sha256": hashlib.sha256(
            embedding_file.read_bytes()
        ).hexdigest(),
        "index_file": index_path.name,
        "chunk_ids": chunk_ids.tolist(),
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def search_chunks(
    query: str,
    chunks_file: Path,
    embedding_file: Path,
    index_file: Path,
    embedding_settings: EmbeddingSettings,
    retrieval_settings: RetrievalSettings,
    embedding_model: Any | None = None,
    retrieval_data: RetrievalData | None = None,
) -> list[dict[str, Any]]:
    """Return the most similar source chunks for one user question."""
    data = (
        retrieval_data
        if retrieval_data is not None
        else load_retrieval_data(chunks_file, embedding_file, index_file)
    )
    index, chunk_ids, chunks_by_id = data.index, data.chunk_ids, data.chunks_by_id
    if (
        data.embedding_model_name
        and data.embedding_model_name != embedding_settings.model_name
    ):
        raise ValueError(
            "The configured embedding model does not match the indexed model. Rebuild the artifacts."
        )

    if not query.strip():
        raise ValueError("The query must not be empty.")
    eligible = [
        i
        for i, cid in enumerate(chunk_ids)
        if not retrieval_settings.library
        or chunks_by_id[str(cid)].get("library") == retrieval_settings.library
    ]
    eligible_set = set(eligible)
    count = retrieval_settings.candidate_k
    rankings = []
    dense_scores = {}
    if retrieval_settings.strategy != "bm25":
        query_vector = embed_query(
            query, embedding_settings, model=embedding_model
        ).astype(np.float32)
        if query_vector.shape != (1, index.d):
            raise ValueError(
                "The query model dimension does not match the FAISS index."
            )
        scores, positions = index.search(
            query_vector,
            index.ntotal if retrieval_settings.library else min(count, index.ntotal),
        )
        dense_scores = {
            int(i): float(s) for s, i in zip(scores[0], positions[0]) if i >= 0
        }
        rankings.append([int(i) for i in positions[0] if i in eligible_set][:count])
    if retrieval_settings.strategy != "dense":
        if data.lexical is None:
            from rank_bm25 import BM25Okapi

            data.lexical = BM25Okapi(
                [
                    tokenize(
                        " ".join(chunks_by_id[str(cid)]["section_path"])
                        + " "
                        + chunks_by_id[str(cid)]["text"]
                    )
                    for cid in chunk_ids
                ]
            )
        scores = data.lexical.get_scores(tokenize(query))
        rankings.append(
            sorted(
                (i for i in eligible if scores[i] > 0), key=lambda i: (-scores[i], i)
            )[:count]
        )
    fused = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, 1):
            fused[position] = fused.get(position, 0.0) + 1 / (60 + rank)
    ordered = sorted(fused, key=lambda i: (-fused[i], i))[:count]
    results = [
        {
            **chunks_by_id[str(chunk_ids[i])],
            "score": fused[i],
            "dense_score": dense_scores.get(i),
        }
        for i in ordered
    ]
    if retrieval_settings.rerank and results:
        model = load_reranker(retrieval_settings.reranker_model)
        scores = model.predict([(query, chunk["text"]) for chunk in results])
        results = sorted(
            (
                {**chunk, "rerank_score": float(score)}
                for chunk, score in zip(results, scores)
            ),
            key=lambda c: c["rerank_score"],
            reverse=True,
        )
    # Overlapping windows from one section should not crowd out other evidence.
    unique = []
    seen = set()
    for chunk in results:
        key = chunk.get("parent_section_id", chunk.get("section_id", chunk["chunk_id"]))
        if key not in seen:
            unique.append(chunk)
            seen.add(key)
        if len(unique) == retrieval_settings.top_k:
            break
    return unique


def tokenize(text: str) -> list[str]:
    """Keep API identifiers intact for the lexical baseline."""
    return re.findall(r"[\w]+", text.lower())


@lru_cache(maxsize=1)
def load_reranker(name: str) -> Any:
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(name, max_length=512, local_files_only=True)
    except OSError:
        return CrossEncoder(name, max_length=512)


def _load_embedding_artifact(embedding_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vectors and IDs, checking FAISS-compatible shape and data type."""
    with np.load(embedding_file, allow_pickle=False) as artifact:
        vectors = artifact["vectors"].astype(np.float32)
        chunk_ids = artifact["chunk_ids"]
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embedding vectors must be a non-empty two-dimensional array.")
    if len(chunk_ids) != vectors.shape[0]:
        raise ValueError("Every embedding vector requires a chunk identifier.")
    if not np.isfinite(vectors).all() or len(set(chunk_ids.tolist())) != len(chunk_ids):
        raise ValueError("Vectors must be finite and chunk IDs must be unique.")
    return vectors, chunk_ids


def _load_chunks_by_id(chunks_file: Path) -> dict[str, dict[str, Any]]:
    """Load chunk metadata used to make search results understandable."""
    chunks = [
        json.loads(line)
        for line in chunks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mapping = {chunk["chunk_id"]: chunk for chunk in chunks}
    if not mapping or len(mapping) != len(chunks):
        raise ValueError("Chunk IDs must be present and unique.")
    return mapping


def _load_faiss() -> Any:
    """Import the optional FAISS dependency only when vector search is requested."""
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError(
            "Install the retrieval dependencies with: python -m pip install -e '.[retrieval]'"
        ) from error
    return faiss
