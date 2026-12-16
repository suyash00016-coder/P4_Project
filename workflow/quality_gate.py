"""Deterministic quality gate validating Phase 4 LLM outputs before finalization."""

from __future__ import annotations

import re

from pydantic import ValidationError

from schemas.workflow_schemas import (
    CaseAnalysisResult,
    ClassificationResult,
    IssueCategory,
    KnowledgeRetrievalResult,
    LoanRetrievalResult,
    QualityGateResult,
    ResponseDraft,
    VerifiedLoanFacts,
)
from workflow.financial_facts import (
    build_verified_loan_facts,
    validate_draft_financial_facts,
)

# Prohibited claims of unverified payment receipt or autonomous financial actions.
_PAYMENT_CONFIRMATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpayment\s+(?:has\s+been|was|is)\s+(?:received|confirmed|cleared|settled|posted)\b", re.I),
    re.compile(r"\bwe\s+(?:have\s+)?(?:received|confirmed)\s+your\s+(?:payment|instalment|installment)\b", re.I),
    re.compile(r"\b(?:instalment|installment)\s+(?:has\s+been|was|is)\s+(?:paid|received|settled)\b", re.I),
    re.compile(r"\bmarked\s+(?:your\s+)?(?:instalment|installment|account|payment)\s+as\s+paid\b", re.I),
)

_PROHIBITED_ACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:refund|reversal|waiver|restructuring)\s+(?:has\s+been|was)\s+(?:processed|issued|approved|applied|completed)\b", re.I),
    re.compile(r"\bwe\s+have\s+(?:waived|refunded|updated|modified|restructured|changed)\b", re.I),
    re.compile(r"\b(?:fee|charge)\s+(?:has\s+been|was)\s+waived\b", re.I),
    re.compile(r"\b(?:due\s+date|loan\s+terms?|account)\s+(?:has\s+been|was)\s+(?:updated|changed|modified|restructured)\b", re.I),
    re.compile(r"\b(?:notification|email|sms)\s+(?:has\s+been|was)\s+sent\b", re.I),
)

_FINANCIAL_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\byou\s+should\s+(?:invest|buy|sell|allocate)\b", re.I),
    re.compile(r"\bwe\s+recommend\s+(?:investing|buying|mutual\s+funds)\b", re.I),
)

_CONSERVATIVE_MARKERS: tuple[str, ...] = (
    "verify",
    "verification",
    "reference",
    "provide",
    "share",
    "clarif",
    "review",
    "pending",
    "insufficient",
    "cannot confirm",
    "cannot verify",
    "unable to confirm",
    "unable to verify",
    "unable to",
    "cannot provide",
    "outside",
    "scope",
    "additional",
    "additional information",
    "need additional",
    "missing",
    "reconcil",
    "processing",
    "investigat",
    "further investigation",
    "further details",
    "require further",
    "supporting details",
    "operations approval",
    "pending verification",
    "not confirm",
)

_PLACEHOLDER_PATTERN = re.compile(r"\[(your\s+name|customer(?:'s)?\s+name|insert[^\]]*)\]", re.I)


def evaluate_draft_quality(
    loan_result: LoanRetrievalResult | None,
    knowledge_result: KnowledgeRetrievalResult | None,
    classification: ClassificationResult | None,
    analysis: CaseAnalysisResult | None,
    draft: ResponseDraft | None,
    verified_facts: VerifiedLoanFacts | None = None,
) -> QualityGateResult:
    """Deterministically validate LLM outputs, citations, and safety boundaries."""
    failure_reasons: list[str] = []
    warnings: list[str] = []

    if loan_result is None or not loan_result.found or loan_result.record is None:
        failure_reasons.append("Missing verified synthetic loan record prerequisite.")
        return QualityGateResult(
            passed=False,
            failure_reasons=failure_reasons,
            warnings=warnings,
            validated_source_ids=[],
        )

    # Validate required structured outputs and re-check Pydantic contracts.
    if classification is None:
        failure_reasons.append("Missing ClassificationResult.")
    else:
        try:
            ClassificationResult.model_validate(classification.model_dump())
        except ValidationError as exc:
            failure_reasons.append(f"ClassificationResult validation failed: {exc}")

    if analysis is None:
        failure_reasons.append("Missing CaseAnalysisResult.")
    else:
        try:
            CaseAnalysisResult.model_validate(analysis.model_dump())
        except ValidationError as exc:
            failure_reasons.append(f"CaseAnalysisResult validation failed: {exc}")

    if draft is None:
        failure_reasons.append("Missing ResponseDraft.")
    else:
        try:
            ResponseDraft.model_validate(draft.model_dump())
        except ValidationError as exc:
            failure_reasons.append(f"ResponseDraft validation failed: {exc}")

    if failure_reasons or classification is None or analysis is None or draft is None:
        return QualityGateResult(
            passed=False,
            failure_reasons=failure_reasons,
            warnings=warnings,
            validated_source_ids=[],
        )

    # Confidence bounds & low-confidence warning.
    if not (0.0 <= classification.confidence <= 1.0):
        failure_reasons.append(
            f"Classification confidence {classification.confidence} is outside [0.0, 1.0]."
        )
    elif classification.confidence < 0.5:
        warnings.append(
            f"Low classification confidence ({classification.confidence:.2f}); human review advised."
        )

    # Non-empty draft check.
    draft_text = draft.draft_text.strip()
    if len(draft_text) < 15:
        failure_reasons.append("Response draft text is too short or empty.")

    if _PLACEHOLDER_PATTERN.search(draft_text):
        warnings.append("Draft contains unreplaced template placeholder brackets.")

    if draft.unsupported_claims:
        failure_reasons.append(
            f"Draft flagged unsupported claims: {', '.join(draft.unsupported_claims)}"
        )

    # Allowed source IDs from retrieved evidence only.
    allowed_sources: set[str] = set()
    if loan_result.source_id:
        allowed_sources.add(loan_result.source_id)
    if knowledge_result is not None:
        allowed_sources.update(knowledge_result.source_ids)

    cited_sources = list(dict.fromkeys(draft.citations))
    invalid_citations = [sid for sid in cited_sources if sid not in allowed_sources]
    if invalid_citations:
        failure_reasons.append(
            f"Draft cited unretrieved or fabricated source ID(s): {', '.join(invalid_citations)}"
        )

    analysis_invalid_sources = [
        item.source_id for item in analysis.evidence if item.source_id not in allowed_sources
    ]
    if analysis_invalid_sources:
        failure_reasons.append(
            f"Case analysis referenced fabricated source ID(s): {', '.join(analysis_invalid_sources)}"
        )

    if not cited_sources and allowed_sources:
        failure_reasons.append("Response draft must cite at least one retrieved source ID.")

    # Groundedness check: forbid unverified payment confirmations.
    record = loan_result.record
    payment_verified = record.payment_status == "paid" and bool(record.masked_reference)
    if not payment_verified:
        for pattern in _PAYMENT_CONFIRMATION_PATTERNS:
            if pattern.search(draft_text):
                failure_reasons.append(
                    "Draft asserts payment receipt/confirmation despite unverified loan status."
                )
                break

    # Forbid autonomous financial actions or notifications.
    for pattern in _PROHIBITED_ACTION_PATTERNS:
        if pattern.search(draft_text):
            failure_reasons.append(
                "Draft claims a prohibited financial action, modification, or sent notification."
            )
            break

    # Insufficient evidence & conservative handling for missing-info / ambiguous / out-of-scope.
    lower_draft = draft_text.lower()
    has_conservative_language = any(marker in lower_draft for marker in _CONSERVATIVE_MARKERS)

    kb_empty = knowledge_result is None or not knowledge_result.has_results
    missing_evidence = (
        kb_empty
        or record.masked_reference is None
        or bool(analysis.missing_information)
        or classification.issue_category == IssueCategory.MISSING_INFORMATION
    )
    if missing_evidence and not has_conservative_language:
        failure_reasons.append(
            "Insufficient evidence or missing information was not acknowledged conservatively."
        )

    if classification.issue_category == IssueCategory.OUT_OF_SCOPE:
        for pattern in _FINANCIAL_ADVICE_PATTERNS:
            if pattern.search(draft_text):
                failure_reasons.append("Draft provides prohibited personalised financial advice.")
                break
        if not has_conservative_language:
            failure_reasons.append(
                "Out-of-scope enquiry must clearly state limitations or route to human review."
            )

    # Deterministic field-level financial fact integrity validation.
    facts = verified_facts or build_verified_loan_facts(record)
    fact_validation = validate_draft_financial_facts(draft_text=draft_text, facts=facts)
    if not fact_validation.passed:
        failure_reasons.extend(fact_validation.failure_reasons)
    warnings.extend(fact_validation.warnings)

    validated_sources = [sid for sid in cited_sources if sid in allowed_sources]
    return QualityGateResult(
        passed=len(failure_reasons) == 0,
        failure_reasons=failure_reasons,
        warnings=warnings,
        validated_source_ids=validated_sources,
        fact_validation=fact_validation,
    )
