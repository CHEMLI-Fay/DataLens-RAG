"""Publish measured aggregates and generated answers without local machine paths."""

import json
from pathlib import Path
from statistics import median

import httpx


def main():
    base = Path("artifacts/evaluation")
    comparisons = {}
    for name in ("dense", "bm25", "hybrid", "hybrid-reranked", "structure"):
        comparisons[name] = json.loads(
            (base / f"{name}-retrieval/summary.json").read_text(encoding="utf-8")
        )
    release = json.loads((base / "release/summary.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (base / "release/results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if len(rows) != 50 or release["questions"] != len(rows):
        raise ValueError("Publish only a completed 50-question release evaluation.")
    release["median_question_seconds"] = median(row["duration_seconds"] for row in rows)
    release["by_split"] = {}
    for split in ("dev", "test"):
        subset = [r for r in rows if r["split"] == split]
        positive = [r for r in subset if r["answerable"]]
        negative = [r for r in subset if not r["answerable"]]
        release["by_split"][split] = {
            "questions": len(subset),
            "answerable": len(positive),
            "unsupported": len(negative),
            "retrieval_hits": sum(bool(r["retrieval_pass"]) for r in positive),
            "answer_format_passes": sum(r["answer_check_pass"] for r in subset),
            "unsupported_abstentions": sum(r["abstained"] for r in negative),
        }
    response = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10)
    response.raise_for_status()
    models = [
        {k: m[k] for k in ("name", "digest", "size")}
        for m in response.json()["models"]
        if m["name"] == release["settings"]["generation"]["model_name"]
    ]
    output = Path("docs")
    output.mkdir(exist_ok=True)
    (output / "evaluation.json").write_text(
        json.dumps(
            {
                "interpretation": "Exploratory document-level retrieval and answer-format checks, not factual accuracy.",
                "retrieval_comparisons": comparisons,
                "release": release,
                "ollama_models": models,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report = (base / "release/evaluation_report.md").read_text(encoding="utf-8")
    # Correct legacy Windows decoding artifacts in the display copy only.
    # Original generated rows remain unchanged in artifacts/evaluation/release.
    for point in (0xE9, 0xE8, 0xEA, 0xE0, 0xF9, 0xE7, 0xEE, 0x2014):
        character = chr(point)
        report = report.replace(character.encode("utf-8").decode("cp1252"), character)
    (output / "evaluation_answers.md").write_text(
        report, encoding="utf-8", newline="\n"
    )
    print(json.dumps(release, indent=2))


if __name__ == "__main__":
    main()
