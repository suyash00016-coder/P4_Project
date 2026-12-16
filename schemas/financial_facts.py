"""Pure deterministic VerifiedLoanFacts builder and prompt serializer."""

from __future__ import annotations

import json

from schemas.workflow_schemas import (
    SyntheticLoanRecord,
    VerifiedFinancialFact,
    VerifiedLoanFacts,
)


def build_verified_loan_facts(record: SyntheticLoanRecord) -> VerifiedLoanFacts:
    """Construct an authoritative, field-labeled fact sheet from a synthetic loan record."""
    source_id = f"LOAN-{record.case_id}"
    due_iso = record.due_date.isoformat()
    last_pay_iso = record.last_payment_date.isoformat() if record.last_payment_date else None
    updated_iso = record.record_updated_at.date().isoformat()
    updated_ts_iso = record.record_updated_at.isoformat()

    facts = {
        "product_type": VerifiedFinancialFact(
            field_name="product_type",
            raw_value=record.product_type,
            formatted_value=record.product_type,
            data_type="string",
            source_id=source_id,
            semantic_meaning="Authoritative loan product category.",
        ),
        "principal_amount": VerifiedFinancialFact(
            field_name="principal_amount",
            raw_value=record.principal_amount,
            formatted_value=f"{record.principal_amount:,.2f}",
            data_type="float",
            source_id=source_id,
            semantic_meaning=(
                "Original sanctioned total loan principal amount; NOT recurring monthly EMI "
                "and NOT remaining outstanding balance."
            ),
        ),
        "outstanding_balance": VerifiedFinancialFact(
            field_name="outstanding_balance",
            raw_value=record.outstanding_balance,
            formatted_value=f"{record.outstanding_balance:,.2f}",
            data_type="float",
            source_id=source_id,
            semantic_meaning=(
                "Total remaining unpaid balance on the loan; NEVER call this an amount paid "
                "or a monthly EMI instalment due."
            ),
        ),
        "emi_amount": VerifiedFinancialFact(
            field_name="emi_amount",
            raw_value=record.emi_amount,
            formatted_value=f"{record.emi_amount:,.2f}",
            data_type="float",
            source_id=source_id,
            semantic_meaning=(
                "Scheduled recurring monthly EMI / instalment amount due for one cycle; "
                "NEVER confuse with outstanding_balance or principal_amount."
            ),
        ),
        "due_date": VerifiedFinancialFact(
            field_name="due_date",
            raw_value=due_iso,
            formatted_value=due_iso,
            data_type="date",
            source_id=source_id,
            semantic_meaning=(
                "Scheduled instalment due date for the current billing cycle; applies specifically "
                "to emi_amount, NOT last_payment_date or record_updated_at."
            ),
        ),
        "payment_status": VerifiedFinancialFact(
            field_name="payment_status",
            raw_value=record.payment_status,
            formatted_value=record.payment_status,
            data_type="string",
            source_id=source_id,
            semantic_meaning=(
                "Authoritative ledger status ('paid', 'pending', 'overdue', 'partial', 'processing'). "
                "Payment completion may be confirmed ONLY if payment_status='paid' and masked_reference is non-null."
            ),
        ),
        "last_payment_date": VerifiedFinancialFact(
            field_name="last_payment_date",
            raw_value=last_pay_iso,
            formatted_value=last_pay_iso or "null (none recorded)",
            data_type="nullable_string",
            source_id=source_id,
            semantic_meaning=(
                "Calendar date of the most recent recorded payment; NEVER use this as the record update date "
                "(record_updated_at) or scheduled due_date."
            ),
        ),
        "masked_reference": VerifiedFinancialFact(
            field_name="masked_reference",
            raw_value=record.masked_reference,
            formatted_value=record.masked_reference or "null (no posted reference)",
            data_type="nullable_string",
            source_id=source_id,
            semantic_meaning=(
                "Posted masked transaction reference ID in the ledger; null means no verified transaction "
                "reference is recorded."
            ),
        ),
        "record_updated_at": VerifiedFinancialFact(
            field_name="record_updated_at",
            raw_value=updated_ts_iso,
            formatted_value=f"{updated_iso} (timestamp: {updated_ts_iso})",
            data_type="datetime",
            source_id=source_id,
            semantic_meaning=(
                "Date/timestamp when the loan record was last updated in the synthetic ledger; NEVER substitute "
                "last_payment_date for record_updated_at."
            ),
        ),
    }

    return VerifiedLoanFacts(case_id=record.case_id, source_id=source_id, facts=facts)


def format_verified_facts_for_prompt(facts: VerifiedLoanFacts) -> str:
    """Serialize VerifiedLoanFacts cleanly with explicit field semantics for LLM prompts."""
    payload = {
        "case_id": facts.case_id,
        "authoritative_source_id": facts.source_id,
        "fields": {
            name: {
                "value": fact.raw_value,
                "display": fact.formatted_value,
                "data_type": fact.data_type,
                "meaning": fact.semantic_meaning,
            }
            for name, fact in facts.facts.items()
        },
        "critical_non_interchangeable_pairs": [
            ["emi_amount (monthly instalment)", "outstanding_balance (total remaining loan balance)"],
            ["last_payment_date (date of last payment)", "record_updated_at (when record was last updated)"],
            ["due_date (instalment due date)", "last_payment_date (date of last payment)"],
        ],
    }
    return json.dumps(payload, indent=2)
