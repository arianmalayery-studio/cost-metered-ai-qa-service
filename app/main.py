from app.metering import CostGovernanceLedger, settings
from app.schemas import ExtractionRequest, WorkflowResponse
from app.workflow import GeminiWorkflowClient, run_metered_extraction_workflow
from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="Cost-Metered AI Workflow & Automated QA Critic Service",
    description=(
        "Multi-step LLM microservice (Creative Solutions Studio) featuring "
        "Pydantic v2 "
        "structured extraction, automated QA Critic validation with "
        "self-correction retries, "
        "and real-time USD token governance."
    ),
    version="1.0.0",
)

ledger = CostGovernanceLedger()


@app.get("/health")
def health() -> dict[str, str | float]:
    today_spend = ledger.get_today_spend_usd()
    return {
        "status": "online",
        "studio": "arianmalayery-studio",
        "daily_spend_usd": today_spend,
        "daily_spend_cap_usd": settings.daily_spend_cap_usd,
        "remaining_budget_usd": round(
            settings.daily_spend_cap_usd - today_spend, 6
        ),
    }


@app.get("/api/v1/governance/budget")
def get_budget_status() -> dict[str, float]:
    today_spend = ledger.get_today_spend_usd()
    return {
        "daily_spend_cap_usd": settings.daily_spend_cap_usd,
        "per_request_cap_usd": settings.per_request_cap_usd,
        "spent_today_usd": today_spend,
        "remaining_today_usd": round(
            max(0.0, settings.daily_spend_cap_usd - today_spend), 6
        ),
        "qa_pass_threshold": settings.qa_pass_threshold,
    }


@app.post("/api/v1/extract-and-verify", response_model=WorkflowResponse)
def extract_and_verify(payload: ExtractionRequest) -> WorkflowResponse:
    if (
        not settings.gemini_api_key
        or settings.gemini_api_key == "your_gemini_api_key_here"
    ):
        raise HTTPException(
            status_code=500,
            detail="Valid GEMINI_API_KEY is not configured in .env",
        )
    try:
        client = GeminiWorkflowClient(api_key=settings.gemini_api_key)
        return run_metered_extraction_workflow(
            raw_text=payload.raw_text,
            ledger=ledger,
            llm_client=client,
            simulate_flawed_first_draft=payload.simulate_flawed_first_draft,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"{type(exc).__name__}: {exc}"
        ) from exc
