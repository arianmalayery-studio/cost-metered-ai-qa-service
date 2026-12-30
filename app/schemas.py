from typing import Literal

from pydantic import BaseModel, Field


class InvoiceLineItem(BaseModel):
    description: str = Field(
        ..., description="Cleaned service or product description"
    )
    quantity: float = Field(..., ge=0.01)
    unit_price_usd: float = Field(..., ge=0)
    line_total_usd: float = Field(..., ge=0)


class ExtractedInvoice(BaseModel):
    vendor_name: str = Field(
        ..., description="Normalized legal or business vendor name"
    )
    invoice_number: str = Field(
        ..., description="Alphanumeric invoice identifier"
    )
    issue_date: str = Field(..., description="ISO-8601 date YYYY-MM-DD")
    currency: Literal["USD"] = "USD"
    line_items: list[InvoiceLineItem] = Field(..., min_length=1)
    subtotal_usd: float = Field(..., ge=0)
    tax_usd: float = Field(default=0.0, ge=0)
    total_usd: float = Field(..., ge=0)
    payment_terms: str = Field(default="Net 30")


class QACriticEvaluation(BaseModel):
    score: float = Field(
        ..., ge=0.0, le=1.0, description="Quality score from 0.0 to 1.0"
    )
    passed: bool = Field(
        ..., description="True only if all factual and arithmetic checks pass"
    )
    defects: list[str] = Field(
        default_factory=list,
        description=(
            "Specific arithmetic mismatches, missing fields, or hallucinations"
        ),
    )
    repair_instructions: str = Field(
        default="",
        description=(
            "Actionable fix instructions for the Extractor node if passed is "
            "False"
        ),
    )


class ExtractionRequest(BaseModel):
    raw_text: str = Field(
        ..., min_length=20, description="Unstructured email, OCR dump, or note"
    )
    simulate_flawed_first_draft: bool = Field(
        default=False,
        description=(
            "Optional demo flag to showcase QA Critic catching and repairing "
            "a flawed draft"
        ),
    )


class AttemptTelemetry(BaseModel):
    attempt: int
    node: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class WorkflowResponse(BaseModel):
    request_id: str
    status: Literal["QA_PASSED", "QA_FAILED_MAX_RETRIES"]
    attempts_used: int
    final_qa_score: float
    extracted_data: ExtractedInvoice
    qa_audit_trail: list[QACriticEvaluation]
    token_ledger: list[AttemptTelemetry]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    remaining_daily_budget_usd: float
