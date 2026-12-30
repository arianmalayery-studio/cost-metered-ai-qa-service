# Cost-Metered AI Workflow & Automated QA Critic Service (FastAPI + Gemini API)

**Studio Reference Architecture — Creative Solutions Studio (`arianmalayery-studio`)**

A production-grade multi-step LLM microservice built with **FastAPI**, **Pydantic v2**, and the **Google Gen AI SDK (`google-genai`)**. Instead of blindly trusting raw LLM outputs or risking runaway API bills, every request passes through a budget circuit-breaker, a schema-enforced Extractor node, and an automated QA Critic + deterministic math auditor that triggers targeted self-correction retries when quality falls below threshold.

---

## System Architecture

```text
+--------------------+    Budget Check     +----------------------------+
|  POST /extract-    | ------------------> |  Cost Governance Ledger    |
|  and-verify        |  Daily & Per-Req    |  (SQLite + JSONL Audit)    |
+--------------------+  Spend Caps (429)   +----------------------------+
                                                        |
                                                        v
+--------------------+    Self-Correction  +----------------------------+
|  QA Critic Node &  | <------------------ |  Structured Extractor Node |
|  Math Auditor      |   Typed JSON +      |  (Gemini + Pydantic v2)    |
|  (Score >= 0.85?)  |   Usage Metadata    +----------------------------+
+--------------------+                                  ^
       |          |                                     |
   [PASS]      [FAIL: Retry w/ Defect Feedback] --------+
       |
       v
+--------------------+
| Verified JSON +    |
| Exact USD Receipt  |
+--------------------+