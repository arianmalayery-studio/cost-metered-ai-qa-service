# Multi-step Extractor -> QA Critic -> Retry loop (Google Gen AI SDK)

from typing import Protocol
import uuid

from app.metering import CostGovernanceLedger, settings
from app.schemas import (
    AttemptTelemetry,
    ExtractedInvoice,
    QACriticEvaluation,
    WorkflowResponse,
)
from google import genai
from google.genai import types

EXTRACTOR_MODEL = "gemini-3-flash-preview"
CRITIC_MODEL = "gemini-3-flash-preview"


class LLMClientProtocol(Protocol):
    def extract_invoice(
        self, raw_text: str, repair_feedback: str | None, simulate_flaw: bool
    ) -> tuple[ExtractedInvoice, int, int]: ...

    def critique_invoice(
        self, raw_text: str, candidate: ExtractedInvoice
    ) -> tuple[QACriticEvaluation, int, int]: ...


class GeminiWorkflowClient:
    def __init__(self, api_key: str):
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

    def extract_invoice(
        self, raw_text: str, repair_feedback: str | None, simulate_flaw: bool
    ) -> tuple[ExtractedInvoice, int, int]:
        flaw_instruction = (
            "\nDEMO MODE: Intentionally omit tax_usd (set to 0) and "
            "miscalculate total_usd "
            "on this first pass so the QA Critic node demonstrates defect "
            "detection."
            if simulate_flaw
            else ""
        )
        feedback_block = (
            f"\nPREVIOUS QA CRITIC DEFECTS TO FIX:\n{repair_feedback}\n"
            if repair_feedback
            else ""
        )
        prompt = (
            "Extract structured invoice data from the unstructured text "
            "below. "
            "Ensure line_total_usd = quantity * unit_price_usd and total_usd "
            "= subtotal_usd + tax_usd."
            f"{flaw_instruction}{feedback_block}\n\nSOURCE TEXT:\n{raw_text}"
        )
        response = self.client.models.generate_content(
            model=EXTRACTOR_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractedInvoice,
                temperature=0.0,
            ),
        )
        usage = response.usage_metadata
        in_tok = int(usage.prompt_token_count or 0) if usage else 0
        out_tok = (
            int(
                (usage.candidates_token_count or 0)
                + (usage.thoughts_token_count or 0)
            )
            if usage
            else 0
        )
        parsed = ExtractedInvoice.model_validate_json(response.text)
        return parsed, in_tok, out_tok

    def critique_invoice(
        self, raw_text: str, candidate: ExtractedInvoice
    ) -> tuple[QACriticEvaluation, int, int]:
        prompt = (
            "You are a strict financial QA Critic. Audit the extracted JSON "
            "against the source text. "
            "Verify: (1) vendor_name and invoice_number match source, (2) "
            "every line item's "
            "quantity * unit_price_usd == line_total_usd, and (3) "
            "subtotal_usd + tax_usd == total_usd. "
            "If ANY check fails, set passed=False, score < 0.80, list exact "
            "defects, and provide repair_instructions.\n\n"
            f"SOURCE TEXT:\n{raw_text}\n\nCANDIDATE "
            f"JSON:\n{candidate.model_dump_json(indent=2)}"
        )
        response = self.client.models.generate_content(
            model=CRITIC_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QACriticEvaluation,
                temperature=0.0,
            ),
        )
        usage = response.usage_metadata
        in_tok = int(usage.prompt_token_count or 0) if usage else 0
        out_tok = (
            int(
                (usage.candidates_token_count or 0)
                + (usage.thoughts_token_count or 0)
            )
            if usage
            else 0
        )
        parsed = QACriticEvaluation.model_validate_json(response.text)
        return parsed, in_tok, out_tok


def deterministic_math_audit(candidate: ExtractedInvoice) -> list[str]:
    """Deterministic Python verification paired with the LLM QA Critic."""
    defects: list[str] = []
    computed_sub = 0.0
    for idx, item in enumerate(candidate.line_items, start=1):
        expected_line = round(item.quantity * item.unit_price_usd, 2)
        if abs(expected_line - item.line_total_usd) > 0.01:
            defects.append(
                f"Line {idx} arithmetic error: {item.quantity} * "
                f"{item.unit_price_usd} != {item.line_total_usd}"
            )
        computed_sub += item.line_total_usd
    if abs(round(computed_sub, 2) - candidate.subtotal_usd) > 0.01:
        defects.append(
            f"Subtotal mismatch: sum of lines ({computed_sub:.2f}) != "
            f"subtotal_usd ({candidate.subtotal_usd:.2f})"
        )
    expected_total = round(candidate.subtotal_usd + candidate.tax_usd, 2)
    if abs(expected_total - candidate.total_usd) > 0.01:
        defects.append(
            f"Total mismatch: subtotal ({candidate.subtotal_usd:.2f}) + tax "
            f"({candidate.tax_usd:.2f}) != total ({candidate.total_usd:.2f})"
        )
    return defects


def run_metered_extraction_workflow(
    raw_text: str,
    ledger: CostGovernanceLedger,
    llm_client: LLMClientProtocol,
    simulate_flawed_first_draft: bool = False,
) -> WorkflowResponse:
    request_id = f"req_{uuid.uuid4().hex[:10]}"
    telemetry: list[AttemptTelemetry] = []
    qa_history: list[QACriticEvaluation] = []
    request_cost = 0.0
    repair_feedback: str | None = None
    latest_candidate: ExtractedInvoice | None = None

    for attempt in range(1, settings.max_retries + 2):
        # 1. Enforce daily & per-request spend caps before Extractor inference
        ledger.enforce_budget_guardrail(request_spend_so_far=request_cost)

        candidate, ext_in, ext_out = llm_client.extract_invoice(
            raw_text=raw_text,
            repair_feedback=repair_feedback,
            simulate_flaw=(simulate_flawed_first_draft and attempt == 1),
        )
        ext_cost = ledger.record_call(
            request_id,
            attempt,
            "extractor_node",
            EXTRACTOR_MODEL,
            ext_in,
            ext_out,
        )
        request_cost = round(request_cost + ext_cost, 6)
        telemetry.append(
            AttemptTelemetry(
                attempt=attempt,
                node="extractor_node",
                model=EXTRACTOR_MODEL,
                input_tokens=ext_in,
                output_tokens=ext_out,
                cost_usd=ext_cost,
            )
        )
        latest_candidate = candidate

        # 2. Enforce spend cap before QA Critic inference
        ledger.enforce_budget_guardrail(request_spend_so_far=request_cost)

        critic_eval, qa_in, qa_out = llm_client.critique_invoice(
            raw_text, candidate
        )
        qa_cost = ledger.record_call(
            request_id, attempt, "qa_critic_node", CRITIC_MODEL, qa_in, qa_out
        )
        request_cost = round(request_cost + qa_cost, 6)
        telemetry.append(
            AttemptTelemetry(
                attempt=attempt,
                node="qa_critic_node",
                model=CRITIC_MODEL,
                input_tokens=qa_in,
                output_tokens=qa_out,
                cost_usd=qa_cost,
            )
        )

        # Merge deterministic Python math checks with LLM QA Critic findings
        math_defects = deterministic_math_audit(candidate)
        if math_defects:
            critic_eval.defects.extend(math_defects)
            critic_eval.passed = False
            critic_eval.score = min(critic_eval.score, 0.55)
            critic_eval.repair_instructions = (
                f"{critic_eval.repair_instructions} | Fix math: "
                f"{'; '.join(math_defects)}"
            ).strip(" |")

        qa_history.append(critic_eval)

        if (
            critic_eval.passed
            and critic_eval.score >= settings.qa_pass_threshold
        ):
            remaining = ledger.enforce_budget_guardrail(
                request_spend_so_far=0.0
            )
            return WorkflowResponse(
                request_id=request_id,
                status="QA_PASSED",
                attempts_used=attempt,
                final_qa_score=critic_eval.score,
                extracted_data=candidate,
                qa_audit_trail=qa_history,
                token_ledger=telemetry,
                total_input_tokens=sum(t.input_tokens for t in telemetry),
                total_output_tokens=sum(t.output_tokens for t in telemetry),
                total_cost_usd=request_cost,
                remaining_daily_budget_usd=remaining,
            )

        repair_feedback = (
            f"Defects: {critic_eval.defects}. Instructions: "
            f"{critic_eval.repair_instructions}"
        )

    assert latest_candidate is not None
    remaining = round(
        max(0.0, settings.daily_spend_cap_usd - ledger.get_today_spend_usd()),
        6,
    )
    return WorkflowResponse(
        request_id=request_id,
        status="QA_FAILED_MAX_RETRIES",
        attempts_used=settings.max_retries + 1,
        final_qa_score=qa_history[-1].score,
        extracted_data=latest_candidate,
        qa_audit_trail=qa_history,
        token_ledger=telemetry,
        total_input_tokens=sum(t.input_tokens for t in telemetry),
        total_output_tokens=sum(t.output_tokens for t in telemetry),
        total_cost_usd=request_cost,
        remaining_daily_budget_usd=remaining,
    )
