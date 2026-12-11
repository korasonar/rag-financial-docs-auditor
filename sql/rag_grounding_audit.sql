-- BigQuery SQL: RAG Faithfulness & Hallucination Abstention Telemetry
SELECT
  engine_mode,
  COUNT(*) AS total_queries,
  ROUND(AVG(CASE WHEN citation_valid THEN 1.0 ELSE 0.0 END) * 100, 2) AS citation_accuracy_pct,
  ROUND(AVG(CASE WHEN faithfulness_pass THEN 1.0 ELSE 0.0 END) * 100, 2) AS faithfulness_rate_pct,
  ROUND(
    AVG(CASE WHEN NOT answerable AND abstention_correct THEN 1.0 ELSE NULL END) * 100,
    2
  ) AS trap_abstention_rate_pct
FROM
  `ai_ops.rag_audit_report`
GROUP BY
  engine_mode
ORDER BY
  faithfulness_rate_pct DESC;