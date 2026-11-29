"""Evaluate structural model-token chunks without overwriting baseline artifacts."""

from dataclasses import replace
from pathlib import Path

from rag_assistant.chunking import chunk_sections
from rag_assistant.config import (
    load_chunking_settings,
    load_embedding_settings,
    load_generation_settings,
    load_retrieval_settings,
)
from rag_assistant.embeddings import create_embeddings, load_embedding_model
from rag_assistant.evaluation import evaluate_questions
from rag_assistant.retrieval import build_faiss_index, load_retrieval_data


def main():
    settings = Path("config/settings.toml")
    embedding = load_embedding_settings(settings)
    model = load_embedding_model(embedding)
    directory = Path("artifacts/structure")
    chunks = directory / "chunks.jsonl"
    embedding_file = directory / "embeddings/chunk_embeddings.npz"
    index = directory / "faiss/chunks.index"
    print("Chunking at paragraph boundaries with a model-token budget...", flush=True)
    records = chunk_sections(
        Path("data/processed/sections.jsonl"),
        chunks,
        replace(load_chunking_settings(settings), strategy="structure"),
        tokenizer=model.tokenizer,
    )
    print(f"Embedding {len(records)} structural chunks...", flush=True)
    create_embeddings(chunks, directory / "embeddings", embedding, 32, False, model)
    build_faiss_index(embedding_file, directory / "faiss")
    data = load_retrieval_data(chunks, embedding_file, index)
    evaluate_questions(
        Path("data/evaluation/questions.jsonl"),
        Path("artifacts/evaluation/structure-retrieval"),
        chunks,
        embedding_file,
        index,
        Path("prompts/answer.txt"),
        embedding,
        load_retrieval_settings(settings),
        load_generation_settings(settings),
        model,
        data,
        progress_callback=lambda i, total, qid: print(f"{i}/{total} {qid}", flush=True),
        retrieval_only=True,
    )


if __name__ == "__main__":
    main()
