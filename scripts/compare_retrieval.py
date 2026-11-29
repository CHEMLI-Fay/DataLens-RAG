"""Compare retrieval strategies with one shared model and corpus snapshot."""

import argparse
from dataclasses import replace
from pathlib import Path

from rag_assistant.config import (
    load_embedding_settings,
    load_generation_settings,
    load_retrieval_settings,
)
from rag_assistant.embeddings import load_embedding_model
from rag_assistant.evaluation import evaluate_questions
from rag_assistant.retrieval import load_retrieval_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Also download and evaluate the cross-encoder.",
    )
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    args = parser.parse_args()
    config = Path("config/settings.toml")
    embedding = load_embedding_settings(config)
    model = load_embedding_model(embedding)
    data = load_retrieval_data(
        Path("data/processed/chunks.jsonl"),
        Path("artifacts/embeddings/chunk_embeddings.npz"),
        Path("artifacts/faiss/chunks.index"),
    )
    variants = [("dense", False), ("bm25", False), ("hybrid", False)]
    if args.rerank:
        variants.append(("hybrid", True))
    for strategy, rerank in variants:
        name = strategy + ("-reranked" if rerank else "")
        print(f"Evaluating {name}...", flush=True)
        evaluate_questions(
            Path("data/evaluation/questions.jsonl"),
            Path(f"artifacts/evaluation/{name}-retrieval"),
            Path("data/processed/chunks.jsonl"),
            Path("artifacts/embeddings/chunk_embeddings.npz"),
            Path("artifacts/faiss/chunks.index"),
            Path("prompts/answer.txt"),
            embedding,
            replace(load_retrieval_settings(config), strategy=strategy, rerank=rerank),
            load_generation_settings(config),
            model,
            data,
            progress_callback=lambda i, total, qid: print(
                f"{i}/{total} {qid}", flush=True
            ),
            retrieval_only=True,
            split=args.split,
        )


if __name__ == "__main__":
    main()
