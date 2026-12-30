# Pytest suite verifying QA retry self-correction & spend-cap enforcement

from app.metering import CostGovernanceLedger, settings
from app.schemas import ExtractedInvoice, InvoiceLineItem, QACriticEvaluation
from app.workflow import run_metered_extraction_workflow
from fastapi import HTTPException
import pytest


class MockSelfCorrectingLLM:
    """Simulates a flawed Attempt 1 that fails QA, then a clean Attempt 2."""

    def __init__(self) -> None:
        self.extract_calls = 0

    def extract_invoice(
        self, raw_text: str, repair_feedback: str | None, simulate_flaw: bool
    ) -> tuple[ExtractedInvoice, int, int]:
        self.extract_calls += 1
        if self.extract_calls == 1:
            # Flawed first draft: missing tax and wrong total
            draft = ExtractedInvoice(
                vendor_name="Northstar Cloud Ops",
                invoice_number="INV-2026-884",
                issue_date="2026-12-28",
                line_items=[
                    InvoiceLineItem(
                        description="Kubernetes Cluster Audit",
                        quantity=2,
                        unit_price_usd=150.0,
                        line_total_usd=300.0,
                    )
                ],
                subtotal_usd=300.0,
                tax_usd=0.0,
                total_usd=250.0,  # Intentional arithmetic defect
            )
            return draft, 420, 180

        # Self-corrected second attempt after QA Critic feedback
        fixed = ExtractedInvoice(
            vendor_name="Northstar Cloud Ops",
            invoice_number="INV-2026-884",
            issue_date="2026-12-28",
            line_items=[
                InvoiceLineItem(
                    description="Kubernetes Cluster Audit",
                    quantity=2,
                    unit_price_usd=150.0,
                    line_total_usd=300.0,
                )
            ],
            subtotal_usd=300.0,
            tax_usd=24.0,
            total_usd=324.0,
        )
        return fixed, 510, 195

    def critique_invoice(
        self, raw_text: str, candidate: ExtractedInvoice
    ) -> tuple[QACriticEvaluation, int, int]:
        if candidate.total_usd != 324.0:
            return (
                QACriticEvaluation(
                    score=0.45,
                    passed=False,
                    defects=[
                        "Missing $24.00 tax and total_usd is 250.0 instead of "
                        "324.0"
                    ],
                    repair_instructions=(
                        "Include tax_usd=24.0 and recalculate total_usd=324.0"
                    ),
                ),
                480,
                95,
            )
        return (
            QACriticEvaluation(
                score=0.98,
                passed=True,
                defects=[],
                repair_instructions="",
            ),
            490,
            60,
        )


def test_qa_critic_catches_defect_and_retries(tmp_path):
    ledger = CostGovernanceLedger(
        db_path=str(tmp_path / "test.db"),
        jsonl_path=str(tmp_path / "audit.jsonl"),
    )
    mock_llm = MockSelfCorrectingLLM()

    result = run_metered_extraction_workflow(
        raw_text=(
            "Invoice INV-2026-884 from Northstar Cloud Ops: 2x Kubernetes "
            "Cluster Audit @ $150, tax $24, total $324."
        ),
        ledger=ledger,
        llm_client=mock_llm,
    )

    assert result.status == "QA_PASSED"
    assert result.attempts_used == 2
    assert result.qa_audit_trail[0].passed is False
    assert result.qa_audit_trail[1].passed is True
    assert result.extracted_data.total_usd == 324.0
    assert result.total_input_tokens == 420 + 480 + 510 + 490
    assert result.total_output_tokens == 180 + 95 + 195 + 60
    assert result.total_cost_usd > 0


def test_daily_spend_cap_circuit_breaker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "daily_spend_cap_usd", 0.001)
    ledger = CostGovernanceLedger(
        db_path=str(tmp_path / "cap.db"),
        jsonl_path=str(tmp_path / "cap.jsonl"),
    )
    # Record a call that exceeds the $0.001 cap
    ledger.record_call(
        "req_seed", 1, "extractor_node", "gemini-3-flash-preview", 5000, 1000
    )

    with pytest.raises(HTTPException) as exc:
        ledger.enforce_budget_guardrail()
    assert exc.value.status_code == 429
    assert "Daily spend cap reached" in exc.value.detail
