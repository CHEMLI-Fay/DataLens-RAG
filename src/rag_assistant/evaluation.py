"""Batch evaluation for retrieval and locally generated answers."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from rag_assistant.config import (
    EmbeddingSettings,
    GenerationSettings,
    RetrievalSettings,
)
from rag_assistant.generation import (
    generate_answer,
    translate_retrieval_query,
    is_abstention,
)
from rag_assistant.retrieval import RetrievalData, search_chunks


CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def evaluate_questions(
    questions_file: Path,
    output_directory: Path,
    chunks_file: Path,
    embedding_file: Path,
    index_file: Path,
    prompt_file: Path,
    embedding_settings: EmbeddingSettings,
    retrieval_settings: RetrievalSettings,
    generation_settings: GenerationSettings,
    embedding_model: Any,
    retrieval_data: RetrievalData,
    progress_callback: Callable[[int, int, str], None] | None = None,
    retrieval_only: bool = False,
    split: str = "all",
) -> list[dict[str, Any]]:
    """Run every question while reusing loaded retrieval artifacts."""
    question_hash = hashlib.sha256(questions_file.read_bytes()).hexdigest()
    prompt_hash = (
        hashlib.sha256(prompt_file.read_bytes()).hexdigest()
        if prompt_file.is_file()
        else None
    )
    questions = _load_questions(questions_file)
    questions = [q for q in questions if split == "all" or q.get("split") == split]
    if not questions:
        raise ValueError("No questions match the selected split.")
    output_directory.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    checkpoint = output_directory / "results.jsonl"
    checkpoint.write_text("", encoding="utf-8")
    for position, item in enumerate(questions, start=1):
        if progress_callback:
            progress_callback(position, len(questions), item["id"])
        started = perf_counter()
        answer = ""
        error = ""
        retrieved: list[dict[str, Any]] = []
        try:
            retrieval_query = (
                item["question"]
                if retrieval_only
                else translate_retrieval_query(item["question"], generation_settings)
            )
            retrieved = search_chunks(
                query=retrieval_query,
                chunks_file=chunks_file,
                embedding_file=embedding_file,
                index_file=index_file,
                embedding_settings=embedding_settings,
                retrieval_settings=retrieval_settings,
                embedding_model=embedding_model,
                retrieval_data=retrieval_data,
            )
            answer = (
                ""
                if retrieval_only
                else generate_answer(
                    question=item["question"],
                    retrieved_chunks=retrieved,
                    settings=generation_settings,
                    prompt_path=prompt_file,
                    retrieval_query=retrieval_query,
                )
            )
        except Exception as caught:
            # Preserve operational failures per question; KeyboardInterrupt still stops the run.
            error = str(caught)

        document_ids = [chunk["document_id"] for chunk in retrieved]
        expected = item["expected_document_ids"]
        expected_ranks = [
            rank
            for rank, document_id in enumerate(document_ids, start=1)
            if document_id in expected
        ]
        citations = [int(label) for label in CITATION_PATTERN.findall(answer)]
        citations_valid = bool(citations) and all(
            1 <= label <= len(retrieved) for label in citations
        )
        abstained = is_abstention(answer)
        retrieval_pass = bool(expected_ranks) if item["answerable"] else None
        answer_pass = (
            bool(answer) and citations_valid and not abstained
            if item["answerable"]
            else abstained
        )
        results.append(
            {
                **item,
                "expected_rank": min(expected_ranks) if expected_ranks else "",
                "top_score": round(float(retrieved[0]["score"]), 4)
                if retrieved
                else "",
                "retrieval_pass": retrieval_pass,
                "retrieved_document_ids": " | ".join(document_ids),
                "retrieved_chunk_ids": " | ".join(
                    chunk.get("chunk_id", "") for chunk in retrieved
                ),
                "retrieved_sources": " | ".join(
                    chunk["source_url"] for chunk in retrieved
                ),
                "answer": answer,
                "answer_word_count": len(answer.split()),
                "citations_valid": citations_valid,
                "abstained": abstained,
                "answer_check_pass": answer_pass,
                "automatic_status": (
                    "RETRIEVAL_ONLY"
                    if retrieval_only
                    else "PASS"
                    if (retrieval_pass is not False) and answer_pass and not error
                    else "REVIEW"
                ),
                "document_recall": len(set(expected) & set(document_ids))
                / len(set(expected))
                if expected
                else None,
                "reciprocal_rank": 1 / min(expected_ranks)
                if expected_ranks
                else 0
                if expected
                else None,
                "split": item.get("split", "dev"),
                "duration_seconds": round(perf_counter() - started, 2),
                "error": error,
            }
        )

        with checkpoint.open("a", encoding="utf-8") as output:
            output.write(json.dumps(results[-1], ensure_ascii=False) + "\n")

    answerable = [r for r in results if r["answerable"]]
    unsupported = [r for r in results if not r["answerable"]]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "questions_sha256": question_hash,
        "prompt_sha256": prompt_hash,
        "corpus_sha256": hashlib.sha256(chunks_file.read_bytes()).hexdigest(),
        "settings": {
            "retrieval": asdict(retrieval_settings),
            "generation": asdict(generation_settings),
            "embedding": asdict(embedding_settings),
        },
        "retrieval_only": retrieval_only,
        "split": split,
        "questions": len(results),
        "answerable": len(answerable),
        "unsupported": len(unsupported),
        "hit_at_k": sum(bool(r["retrieval_pass"]) for r in answerable) / len(answerable)
        if answerable
        else None,
        "document_recall_at_k": sum(r["document_recall"] for r in answerable)
        / len(answerable)
        if answerable
        else None,
        "mrr": sum(r["reciprocal_rank"] for r in answerable) / len(answerable)
        if answerable
        else None,
        "abstentions_on_unsupported": sum(r["abstained"] for r in unsupported)
        if not retrieval_only
        else None,
        "false_abstentions": sum(r["abstained"] for r in answerable)
        if not retrieval_only
        else None,
        "answer_format_passes": sum(r["answer_check_pass"] for r in results)
        if not retrieval_only
        else None,
        "errors": sum(bool(r["error"]) for r in results),
        "duration_seconds": sum(r["duration_seconds"] for r in results),
    }
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output_directory / "evaluation_results.csv", results)
    _write_report(output_directory / "evaluation_report.md", results)
    return results


def _load_questions(path: Path) -> list[dict[str, Any]]:
    questions = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Evaluation questions must have unique IDs and be non-empty.")
    for q in questions:
        if not q.get("question", "").strip() or type(q.get("answerable")) is not bool:
            raise ValueError(
                "Every question needs text and a boolean answerability label."
            )
        if bool(q.get("expected_document_ids")) != q["answerable"]:
            raise ValueError(
                "Answerable questions need expected documents; unsupported questions must not have them."
            )
    return questions


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = list(results[0])
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["expected_document_ids"] = " | ".join(row["expected_document_ids"])
            writer.writerow(row)


def _write_report(path: Path, results: list[dict[str, Any]]) -> None:
    total = len(results)
    retrieval_passes = sum(bool(result["retrieval_pass"]) for result in results)
    answer_passes = sum(bool(result["answer_check_pass"]) for result in results)
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Questions: {total}",
        f"- Answerable questions with an expected source: {retrieval_passes}/{sum(r['answerable'] for r in results)}",
        f"- Answer format checks passed: {answer_passes}/{total}",
        "- Automatic checks cover expected-source retrieval, citation labels, abstention, and execution errors.",
        "- They do not prove factual correctness or complete support; answers marked PASS still require human review.",
        "",
    ]
    for result in results:
        lines.extend(
            [
                f"## {result['id']} â€” {result['automatic_status']}",
                "",
                f"**Question:** {result['question']}",
                "",
                f"**Expected documents:** {', '.join(result['expected_document_ids']) or 'Out of corpus'}",
                "",
                f"**Expected source rank:** {result['expected_rank'] or 'Not retrieved'}",
                "",
                f"**Checks:** retrieval={result['retrieval_pass']}, citations={result['citations_valid']}, "
                f"abstained={result['abstained']}, duration={result['duration_seconds']}s",
                "",
                "**Answer:**",
                "",
                result["answer"] or f"ERROR: {result['error']}",
                "",
                "**Retrieved sources:**",
                "",
            ]
        )
        lines.extend(
            f"- {source}"
            for source in result["retrieved_sources"].split(" | ")
            if source
        )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
