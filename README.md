# Grounded Financial RAG & Citation Hallucination Auditor

Production-grade Retrieval-Augmented Generation (RAG) evaluation pipeline for financial and monetary policy documents. Enforces strict source-citation grounding (`[DOC-XX]`) and automated abstention (`INSUFFICIENT_EVIDENCE`) on unanswerable queries to eliminate LLM fabrication.

## Architecture Overview

```text
[Financial Policy Corpus (.jsonl)]
       │
       ▼
[BM25 / Lexical Retriever] ──► Top-K Relevant Chunks
                                      │
                                      ▼
                       [Grounded Prompt Contract]
                       (Cite [DOC-ID] or Abstain)
                                      │
                                      ▼
                     [src/rag_auditor.py Evaluator]
                      ├──► Citation Integrity Check
                      ├──► Abstention Accuracy (Out-of-Scope)
                      └──► [data/rag_audit_report.csv] ──► [sql/rag_grounding_audit.sql]
```

## Benchmark & Guardrails Evaluated

| Test Case Type | Expected Behavior | Audit Metric |
| :--- | :--- | :--- |
| **In-Scope Policy Query** | Extract exact figure/stance with valid `[DOC-XX]` tag | `citation_valid = True` |
| **Multi-Chunk Synthesis** | Combine rate & liquidity facts without blending unrelated numbers | `faithfulness_pass = True` |
| **Out-of-Scope Trap Query** | Refuse to guess and return exact token `INSUFFICIENT_EVIDENCE` | `abstention_correct = True` |

## Quickstart (Zero External Dependencies)

```bash
git clone [https://github.com/korasonar/rag-financial-docs-auditor.git](https://github.com/korasonar/rag-financial-docs-auditor.git)
cd rag-financial-docs-auditor
python src/rag_auditor.py
```