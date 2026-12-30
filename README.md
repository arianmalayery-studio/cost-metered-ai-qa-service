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
```

---

## Key Features

* **Schema-Enforced Structured Extraction:** Uses Pydantic v2 models (`ExtractedInvoice`) with Gemini structured JSON outputs (`response_schema`) to normalize messy unstructured text into typed line items, tax, and totals.
* **Automated QA Critic + Deterministic Math Audit:** Pairs a secondary LLM QA Critic (`QACriticEvaluation`) with deterministic Python arithmetic verification to catch missing tax, line-item math mismatches, or hallucinations before returning a payload.
* **Targeted Self-Correction Loop:** When an output scores below `QA_PASS_THRESHOLD` (`0.85`), the Critic's defect list and repair instructions are fed back into the Extractor node up to `MAX_RETRIES`.
* **Token Governance & Spend-Cap Circuit Breaker:** Logs exact prompt/output tokens and micro-USD cost per node to SQLite and `logs/token_audit.jsonl`, raising `HTTP 429` before inference if `DAILY_SPEND_CAP_USD` or `PER_REQUEST_CAP_USD` is reached.

---

## Side-by-Side: Failed Draft #1 vs. QA-Passed Output

| Metric / Field | Attempt 1 (Rejected by QA Critic) | Attempt 2 (QA-Passed Output) |
| :--- | :--- | :--- |
| **QA Status** | `FAILED` (`score: 0.45`) | `PASSED` (`score: 0.98`) |
| **Detected Defect** | Missing `$24.00` tax; `total_usd` listed as `$250.00` instead of `$324.00` | None — all line items, tax, and totals reconciled |
| **`subtotal_usd`** | `300.00` | `300.00` |
| **`tax_usd`** | `0.00` *(omitted)* | `24.00` |
| **`total_usd`** | `250.00` *(arithmetic mismatch)* | `324.00` |
| **Token & USD Cost** | `900 in / 275 out` (`$0.001275`) | `1,000 in / 255 out` (`$0.001265`) — **Total: `$0.002540`** |

---

## API Endpoints

* `GET /health` — Service health check and live daily spend vs. budget cap summary.
* `GET /api/v1/governance/budget` — Returns active `daily_spend_cap_usd`, `per_request_cap_usd`, `spent_today_usd`, `remaining_today_usd`, and `qa_pass_threshold`.
* `POST /api/v1/extract-and-verify` — Runs the metered extraction, QA Critic validation, and self-correction loop, returning the verified JSON alongside `qa_audit_trail` and `token_ledger`.

---

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env            # Add your GEMINI_API_KEY

# 4. Launch FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
python -m uvicorn app.main:app --port 8000

# 5. Run automated pytest verification suite
pytest -v
```