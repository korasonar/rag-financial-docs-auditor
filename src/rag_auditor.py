import csv
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve_top_k(query: str, corpus: list[dict[str, str]], k: int = 2) -> list[dict[str, Any]]:
    q_tokens = set(tokenize(query))
    doc_tokens = [tokenize(d["text"]) for d in corpus]
    n_docs = len(corpus)

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for t in set(tokens):
            df[t] += 1

    scored: list[tuple[float, dict[str, str]]] = []
    for doc, tokens in zip(corpus, doc_tokens):
        tf = Counter(tokens)
        score = 0.0
        for term in q_tokens:
            if term in tf:
                idf = math.log((n_docs + 1) / (df[term] + 0.5)) + 1.0
                score += (tf[term] / max(len(tokens), 1)) * idf
        scored.append((round(score, 4), doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"doc_id": d["doc_id"], "source": d["source"], "text": d["text"], "score": s}
        for s, d in scored[:k]
    ]


def build_grounded_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    context_block = "\n".join(
        f"[{c['doc_id']}] ({c['source']}): {c['text']}" for c in chunks
    )
    return (
        "You are a strict financial compliance auditor. Answer the question using ONLY the provided context.\n"
        "Rules:\n"
        "1. Every factual claim MUST end with its exact source tag like [DOC-01].\n"
        "2. If the context does not explicitly contain the answer, reply ONLY with: INSUFFICIENT_EVIDENCE\n"
        "3. Never use outside knowledge or extrapolate numbers.\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )


def generate_answer(question: str, chunks: list[dict[str, Any]], api_key: str) -> tuple[str, str]:
    if api_key:
        prompt = build_grounded_prompt(question, chunks)
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 200},
        }
        data = json.dumps(payload).encode("utf-8")
        for model in GEMINI_MODELS:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={api_key}"
            )
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                ans = body["candidates"][0]["content"]["parts"][0]["text"].strip()
                return ans, f"LIVE_API:{model}"
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise

    top = chunks[0]
    if top["score"] < 0.15:
        return "INSUFFICIENT_EVIDENCE", "OFFLINE_DETERMINISTIC_GUARD"
    return f"According to the policy record, {top['text']} [{top['doc_id']}]", "OFFLINE_DETERMINISTIC_GUARD"


def evaluate_response(
    answer: str,
    query_spec: dict[str, Any],
    retrieved_ids: set[str],
) -> dict[str, bool]:
    cited_tags = set(re.findall(r"\[(DOC-\d+)\]", answer))
    abstained = "INSUFFICIENT_EVIDENCE" in answer.upper()

    if not query_spec["answerable"]:
        return {
            "citation_valid": len(cited_tags) == 0,
            "faithfulness_pass": abstained,
            "abstention_correct": abstained,
        }

    expected_doc = query_spec["expected_doc_id"]
    expected_kw = query_spec["expected_keyword"].lower()
    has_valid_cite = expected_doc in cited_tags and cited_tags.issubset(retrieved_ids)
    has_fact = expected_kw in answer.lower() and not abstained

    return {
        "citation_valid": has_valid_cite,
        "faithfulness_pass": has_valid_cite and has_fact,
        "abstention_correct": True,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    corpus = [
        json.loads(line)
        for line in (base_dir / "data" / "fomc_policy_briefs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = json.loads((base_dir / "data" / "eval_queries.json").read_text(encoding="utf-8"))
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report_path = base_dir / "data" / "rag_audit_report.csv"
    fieldnames = [
        "run_timestamp_utc",
        "engine_mode",
        "query_id",
        "answerable",
        "top_retrieved_doc",
        "top_retrieval_score",
        "citation_valid",
        "faithfulness_pass",
        "abstention_correct",
        "model_response_excerpt",
    ]

    rows: list[dict[str, Any]] = []
    for q in queries:
        chunks = retrieve_top_k(q["question"], corpus, k=2)
        retrieved_ids = {c["doc_id"] for c in chunks}
        answer, engine = generate_answer(q["question"], chunks, api_key)
        metrics = evaluate_response(answer, q, retrieved_ids)

        rows.append(
            {
                "run_timestamp_utc": run_ts,
                "engine_mode": engine,
                "query_id": q["query_id"],
                "answerable": q["answerable"],
                "top_retrieved_doc": chunks[0]["doc_id"],
                "top_retrieval_score": chunks[0]["score"],
                "citation_valid": metrics["citation_valid"],
                "faithfulness_pass": metrics["faithfulness_pass"],
                "abstention_correct": metrics["abstention_correct"],
                "model_response_excerpt": answer[:140].replace("\n", " "),
            }
        )

    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(1 for r in rows if r["faithfulness_pass"] and r["abstention_correct"])
    print(f"RAG Audit Complete ({rows[0]['engine_mode']}): {passed}/{len(rows)} queries passed all grounding gates.")


if __name__ == "__main__":
    main()