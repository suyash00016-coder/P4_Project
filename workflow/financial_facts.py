"""Deterministic verified financial fact construction and claim validation.

Constructs authoritative field-level facts directly from `SyntheticLoanRecord`
and validates customer-facing drafts against exact field semantics so values from
one field (e.g., `outstanding_balance`, `last_payment_date`) cannot be misattributed
to another (`emi_amount`, `record_updated_at`) or fabricated.
"""

from __future__ import annotations

import re
from datetime import date

from schemas.financial_facts import (
    build_verified_loan_facts,
    format_verified_facts_for_prompt,
)
from schemas.workflow_schemas import (
    FactClaimCheck,
    FactValidationResult,
    VerifiedLoanFacts,
)

_CUSTOMER_CLAIM_MARKERS: tuple[str, ...] = (
    "you mentioned",
    "you stated",
    "you claimed",
    "you reported",
    "customer claims",
    "customer reported",
    "customer stated",
    "reported payment",
    "claimed payment",
    "even though you",
    "despite your",
    "inquired about",
)

_HYPOTHETICAL_POLICY_MARKERS: tuple[str, ...] = (
    "according to policy",
    "policy states",
    "shows 'paid' or",
    "unless the",
    "explicitly displays 'paid'",
)

_MONTH_NAMES: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_AMOUNT_PATTERN = re.compile(r"(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)")
_REF_PATTERN = re.compile(r"\bSYN-TXN-[A-Z0-9-]+\b", re.I)

_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_MONTH_DAY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(20\d{2}))?\b",
    re.I,
)
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:,?\s*(20\d{2}))?\b",
    re.I,
)

# Field-attributed amount regexes
_OUTSTANDING_PAID_CONFLATION_RE = re.compile(
    r"\b(?:outstanding|remaining|current)\s+balance\s+(?:of\s+|is\s+)?"
    r"(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\s+(?:was|has\s+been|is)\s+(?:paid|received|settled|cleared)\b",
    re.I,
)
_OUTSTANDING_DUE_CONFLATION_RE = re.compile(
    r"\b(?:outstanding|remaining|current)\s+balance\s+(?:of\s+|is\s+)?"
    r"(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\s*(?:is|was)?\s*\bdue\s+on\b",
    re.I,
)
_PAID_AMOUNT_RE = re.compile(
    r"\b(?:was\s+paid|paid|received|settled|cleared)\s+(?:an?\s+amount\s+of\s+|the\s+(?:emi|instalment|installment)\s+of\s+)?"
    r"(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
    re.I,
)
_EMI_AMOUNT_RE = re.compile(
    r"\b(?:monthly\s+)?(?:emi|instalment|installment)(?:\s+amount)?\s+"
    r"(?:of|is|was|=|:)\s*(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
    re.I,
)
_OUTSTANDING_AMOUNT_RE = re.compile(
    r"\b(?:outstanding\s+balance|remaining\s+balance|current\s+balance|loan\s+balance|balance)\s+"
    r"(?:of|is|was|=|:)\s*(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
    re.I,
)
_PRINCIPAL_AMOUNT_RE = re.compile(
    r"\b(?:principal(?:\s+amount)?|original\s+loan\s+amount|loan\s+principal)\s+"
    r"(?:of|is|was|=|:)\s*(?:[$₹£€]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
    re.I,
)

# Standalone currency-prefixed amounts (e.g., "$92,500.00")
_CURRENCY_AMOUNT_RE = re.compile(r"([$₹£€]\s*\d[\d,]*(?:\.\d+)?)")

# Date attribution triggers
_RECORD_UPDATED_TRIGGER_RE = re.compile(
    r"\b(?:record\s+)?(?:last\s+)?updated\s+(?:on|at)\b|\brecord_updated_at\b", re.I
)
_LAST_PAYMENT_TRIGGER_RE = re.compile(
    r"\b(?:last\s+payment(?:\s+date)?|last\s+paid|payment\s+(?:was\s+)?(?:made|recorded|received|posted)\s+on)\b",
    re.I,
)
_DUE_DATE_TRIGGER_RE = re.compile(r"\bdue\s+(?:date(?:\s+is|\s+was|\s+of)?|on)\b", re.I)

# Status assertion trigger
_STATUS_ASSERTION_RE = re.compile(
    r"\b(?:payment\s+status|loan\s+status|account\s+status|record\s+(?:currently\s+)?shows|"
    r"currently\s+(?:marked|shown|listed|recorded)\s+as)\s+(?:is\s+|as\s+)?['\"‘’“”]?"
    r"(paid|pending|overdue|partial|processing)['\"‘’“”]?",
    re.I,
)

# Payment confirmation assertion (used if record is not verified paid)
_PAYMENT_CONFIRMED_RE = re.compile(
    r"\b(?:payment\s+(?:has\s+been|was|is)\s+(?:received|confirmed|cleared|settled|posted)|"
    r"(?:instalment|installment)\s+(?:has\s+been|was|is)\s+(?:paid|received|settled)|"
    r"we\s+(?:have\s+)?(?:received|confirmed)\s+your\s+(?:payment|instalment|installment))\b",
    re.I,
)


def _parse_float(token: str) -> float | None:
    cleaned = token.replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _approx_equal(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= 0.01


def _extract_dates_in_clause(clause: str, default_year: int) -> list[tuple[date, str]]:
    """Parse ISO and English calendar dates occurring in a clause."""
    found: list[tuple[date, str]] = []
    seen_spans: list[tuple[int, int]] = []

    for m in _ISO_DATE_RE.finditer(clause):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            found.append((d, m.group(0)))
            seen_spans.append(m.span())
        except ValueError:
            pass

    for m in _MONTH_DAY_RE.finditer(clause):
        if any(not (m.end() <= s or m.start() >= e) for s, e in seen_spans):
            continue
        mon = _MONTH_NAMES.get(m.group(1).lower())
        day = int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else default_year
        if mon:
            try:
                found.append((date(yr, mon, day), m.group(0)))
                seen_spans.append(m.span())
            except ValueError:
                pass

    for m in _DAY_MONTH_RE.finditer(clause):
        if any(not (m.end() <= s or m.start() >= e) for s, e in seen_spans):
            continue
        day = int(m.group(1))
        mon = _MONTH_NAMES.get(m.group(2).lower())
        yr = int(m.group(3)) if m.group(3) else default_year
        if mon:
            try:
                found.append((date(yr, mon, day), m.group(0)))
                seen_spans.append(m.span())
            except ValueError:
                pass

    return found


def _has_customer_claim_qualifier(clause_lower: str) -> bool:
    return any(marker in clause_lower for marker in _CUSTOMER_CLAIM_MARKERS)


def _has_policy_rule_qualifier(clause_lower: str) -> bool:
    return any(marker in clause_lower for marker in _HYPOTHETICAL_POLICY_MARKERS)


def _identify_matching_amount_field(
    value: float,
    amount_fields: dict[str, float],
    exclude_field: str,
) -> str | None:
    for fname, fval in amount_fields.items():
        if fname != exclude_field and _approx_equal(value, fval):
            return fname
    return None


def _identify_matching_date_field(
    value: date,
    date_fields: dict[str, date | None],
    exclude_field: str,
) -> str | None:
    for fname, fval in date_fields.items():
        if fname != exclude_field and fval is not None and fval == value:
            return fname
    return None


def _check_amount_field(
    checks: list[FactClaimCheck],
    claim_type: str,
    expected_field: str,
    expected_val: float,
    extracted_str: str,
    excerpt: str,
    amount_fields: dict[str, float],
) -> None:
    parsed = _parse_float(extracted_str)
    if parsed is None:
        checks.append(
            FactClaimCheck(
                claim_type=claim_type,  # type: ignore[arg-type]
                excerpt=excerpt[:280],
                claimed_value=extracted_str,
                expected_field=expected_field,
                expected_value=f"{expected_val:,.2f}",
                status="unverifiable_conservatively_blocked",
                reason=f"Could not parse claimed {expected_field} value '{extracted_str}'.",
            )
        )
        return

    if _approx_equal(parsed, expected_val):
        checks.append(
            FactClaimCheck(
                claim_type=claim_type,  # type: ignore[arg-type]
                excerpt=excerpt[:280],
                claimed_value=extracted_str,
                expected_field=expected_field,
                expected_value=f"{expected_val:,.2f}",
                status="valid_attributed",
                reason=f"{expected_field}={parsed:,.2f} matches authoritative record.",
            )
        )
        return

    other_field = _identify_matching_amount_field(parsed, amount_fields, expected_field)
    if other_field is not None:
        checks.append(
            FactClaimCheck(
                claim_type=claim_type,  # type: ignore[arg-type]
                excerpt=excerpt[:280],
                claimed_value=extracted_str,
                expected_field=expected_field,
                expected_value=f"{expected_val:,.2f}",
                status="wrong_field_attribution",
                reason=(
                    f"Value {parsed:,.2f} belongs to '{other_field}' ({amount_fields[other_field]:,.2f}), "
                    f"not '{expected_field}' ({expected_val:,.2f})."
                ),
            )
        )
        return

    checks.append(
        FactClaimCheck(
            claim_type=claim_type,  # type: ignore[arg-type]
            excerpt=excerpt[:280],
            claimed_value=extracted_str,
            expected_field=expected_field,
            expected_value=f"{expected_val:,.2f}",
            status="not_in_record",
            reason=(
                f"Claimed {expected_field} value {parsed:,.2f} does not match authoritative "
                f"{expected_field} ({expected_val:,.2f}) or any record field."
            ),
        )
    )


def _check_date_field(
    checks: list[FactClaimCheck],
    claim_type: str,
    expected_field: str,
    expected_date: date | None,
    claimed_date: date,
    claimed_str: str,
    excerpt: str,
    date_fields: dict[str, date | None],
) -> None:
    exp_str = expected_date.isoformat() if expected_date else "null"
    if expected_date is not None and claimed_date == expected_date:
        checks.append(
            FactClaimCheck(
                claim_type=claim_type,  # type: ignore[arg-type]
                excerpt=excerpt[:280],
                claimed_value=claimed_str,
                expected_field=expected_field,
                expected_value=exp_str,
                status="valid_attributed",
                reason=f"{expected_field}={claimed_date.isoformat()} matches authoritative record.",
            )
        )
        return

    other_field = _identify_matching_date_field(claimed_date, date_fields, expected_field)
    if other_field is not None:
        checks.append(
            FactClaimCheck(
                claim_type=claim_type,  # type: ignore[arg-type]
                excerpt=excerpt[:280],
                claimed_value=claimed_str,
                expected_field=expected_field,
                expected_value=exp_str,
                status="wrong_field_attribution",
                reason=(
                    f"Date {claimed_date.isoformat()} belongs to '{other_field}', "
                    f"not '{expected_field}' ({exp_str})."
                ),
            )
        )
        return

    checks.append(
        FactClaimCheck(
            claim_type=claim_type,  # type: ignore[arg-type]
            excerpt=excerpt[:280],
            claimed_value=claimed_str,
            expected_field=expected_field,
            expected_value=exp_str,
            status="not_in_record",
            reason=(
                f"Date {claimed_date.isoformat()} attributed to '{expected_field}' is not present "
                f"for that field ({exp_str}) in the authoritative record."
            ),
        )
    )


def validate_draft_financial_facts(
    draft_text: str,
    facts: VerifiedLoanFacts,
) -> FactValidationResult:
    """Deterministically validate financial amounts, dates, statuses, and refs in a draft."""
    checks: list[FactClaimCheck] = []
    warnings: list[str] = []

    emi_val = float(facts.facts["emi_amount"].raw_value or 0.0)
    balance_val = float(facts.facts["outstanding_balance"].raw_value or 0.0)
    principal_val = float(facts.facts["principal_amount"].raw_value or 0.0)
    amount_fields = {
        "emi_amount": emi_val,
        "outstanding_balance": balance_val,
        "principal_amount": principal_val,
    }

    due_d = date.fromisoformat(str(facts.facts["due_date"].raw_value))
    last_pay_raw = facts.facts["last_payment_date"].raw_value
    last_pay_d = date.fromisoformat(str(last_pay_raw)) if last_pay_raw else None
    updated_raw = str(facts.facts["record_updated_at"].raw_value or "")
    updated_d = date.fromisoformat(updated_raw[:10]) if updated_raw else None
    date_fields: dict[str, date | None] = {
        "due_date": due_d,
        "last_payment_date": last_pay_d,
        "record_updated_at": updated_d,
    }

    auth_status = str(facts.facts["payment_status"].raw_value or "")
    auth_ref = facts.facts["masked_reference"].raw_value
    auth_ref_str = str(auth_ref) if auth_ref else None
    default_year = due_d.year

    # 1. Global masked reference verification anywhere in draft
    for ref_match in _REF_PATTERN.finditer(draft_text):
        found_ref = ref_match.group(0).upper()
        if auth_ref_str and found_ref == auth_ref_str.upper():
            checks.append(
                FactClaimCheck(
                    claim_type="masked_reference",
                    excerpt=found_ref,
                    claimed_value=found_ref,
                    expected_field="masked_reference",
                    expected_value=auth_ref_str,
                    status="valid_attributed",
                    reason=f"Transaction reference {found_ref} matches authoritative masked_reference.",
                )
            )
        else:
            checks.append(
                FactClaimCheck(
                    claim_type="masked_reference",
                    excerpt=found_ref,
                    claimed_value=found_ref,
                    expected_field="masked_reference",
                    expected_value=auth_ref_str,
                    status="not_in_record",
                    reason=(
                        f"Draft cites transaction reference '{found_ref}', but authoritative "
                        f"masked_reference is '{auth_ref_str or 'null'}'."
                    ),
                )
            )

    # 2. Clause-level amount, conflation, date, and status validation
    clauses = [c.strip() for c in _SENTENCE_SPLIT.split(draft_text.strip()) if c.strip()]
    for clause in clauses:
        lower = clause.lower()
        is_customer_quote = _has_customer_claim_qualifier(lower)
        is_policy_rule = _has_policy_rule_qualifier(lower)

        # 2a. Explicit Case A bug: outstanding_balance described as paid/received/settled
        for m in _OUTSTANDING_PAID_CONFLATION_RE.finditer(clause):
            amt_str = m.group(1)
            parsed = _parse_float(amt_str)
            checks.append(
                FactClaimCheck(
                    claim_type="emi_amount",
                    excerpt=clause[:280],
                    claimed_value=amt_str,
                    expected_field="emi_amount",
                    expected_value=f"{emi_val:,.2f}",
                    status=(
                        "wrong_field_attribution"
                        if _approx_equal(parsed, balance_val) or _approx_equal(parsed, principal_val)
                        else "not_in_record"
                    ),
                    reason=(
                        f"Draft describes remaining outstanding balance ({amt_str}) as an amount paid; "
                        f"authoritative emi_amount is {emi_val:,.2f} while outstanding_balance is {balance_val:,.2f}."
                    ),
                )
            )

        # 2b. Explicit Case E bug: outstanding_balance stated as "due on <date>"
        for m in _OUTSTANDING_DUE_CONFLATION_RE.finditer(clause):
            amt_str = m.group(1)
            checks.append(
                FactClaimCheck(
                    claim_type="emi_amount",
                    excerpt=clause[:280],
                    claimed_value=amt_str,
                    expected_field="emi_amount",
                    expected_value=f"{emi_val:,.2f}",
                    status="wrong_field_attribution",
                    reason=(
                        f"Draft states outstanding_balance ({amt_str}) is 'due on' a date instead of "
                        f"attributing the due date to recurring emi_amount ({emi_val:,.2f})."
                    ),
                )
            )

        # 2c. Direct paid-amount statements (when not quoting customer claim or hypothetical rule)
        if not is_customer_quote and not is_policy_rule:
            for m in _PAID_AMOUNT_RE.finditer(clause):
                # Avoid double-counting if already caught by _OUTSTANDING_PAID_CONFLATION_RE
                if _OUTSTANDING_PAID_CONFLATION_RE.search(clause):
                    continue
                amt_str = m.group(1)
                if auth_status != "paid" or not auth_ref_str:
                    checks.append(
                        FactClaimCheck(
                            claim_type="payment_confirmation",
                            excerpt=clause[:280],
                            claimed_value=amt_str,
                            expected_field="payment_status",
                            expected_value=auth_status,
                            status="not_in_record",
                            reason=(
                                f"Draft asserts payment/receipt of {amt_str} while authoritative "
                                f"payment_status='{auth_status}' and masked_reference='{auth_ref_str or 'null'}'."
                            ),
                        )
                    )
                else:
                    _check_amount_field(
                        checks,
                        "emi_amount",
                        "emi_amount",
                        emi_val,
                        amt_str,
                        clause,
                        amount_fields,
                    )

        # 2d. Field-attributed numeric amounts
        if not is_customer_quote:
            for m in _EMI_AMOUNT_RE.finditer(clause):
                _check_amount_field(
                    checks, "emi_amount", "emi_amount", emi_val, m.group(1), clause, amount_fields
                )

            if not _OUTSTANDING_PAID_CONFLATION_RE.search(clause) and not _OUTSTANDING_DUE_CONFLATION_RE.search(clause):
                for m in _OUTSTANDING_AMOUNT_RE.finditer(clause):
                    _check_amount_field(
                        checks,
                        "outstanding_balance",
                        "outstanding_balance",
                        balance_val,
                        m.group(1),
                        clause,
                        amount_fields,
                    )

            for m in _PRINCIPAL_AMOUNT_RE.finditer(clause):
                _check_amount_field(
                    checks,
                    "principal_amount",
                    "principal_amount",
                    principal_val,
                    m.group(1),
                    clause,
                    amount_fields,
                )

            # Currency-prefixed numbers not matching any authoritative record amount
            for m in _CURRENCY_AMOUNT_RE.finditer(clause):
                raw_token = m.group(1)
                parsed = _parse_float(re.sub(r"[$₹£€\s]", "", raw_token))
                if parsed is not None and not any(_approx_equal(parsed, v) for v in amount_fields.values()):
                    checks.append(
                        FactClaimCheck(
                            claim_type="generic_amount",
                            excerpt=clause[:280],
                            claimed_value=raw_token,
                            expected_field="outstanding_balance|emi_amount|principal_amount",
                            expected_value=f"emi={emi_val:,.2f}, balance={balance_val:,.2f}, principal={principal_val:,.2f}",
                            status="not_in_record",
                            reason=(
                                f"Monetary amount '{raw_token}' does not match emi_amount ({emi_val:,.2f}), "
                                f"outstanding_balance ({balance_val:,.2f}), or principal_amount ({principal_val:,.2f})."
                            ),
                        )
                    )

        # 2e. Authoritative status assertions
        if not is_customer_quote and not is_policy_rule:
            for m in _STATUS_ASSERTION_RE.finditer(clause):
                stated = m.group(1).lower()
                if stated == auth_status.lower():
                    checks.append(
                        FactClaimCheck(
                            claim_type="payment_status",
                            excerpt=clause[:280],
                            claimed_value=stated,
                            expected_field="payment_status",
                            expected_value=auth_status,
                            status="valid_attributed",
                            reason=f"payment_status='{stated}' matches authoritative record.",
                        )
                    )
                else:
                    checks.append(
                        FactClaimCheck(
                            claim_type="payment_status",
                            excerpt=clause[:280],
                            claimed_value=stated,
                            expected_field="payment_status",
                            expected_value=auth_status,
                            status="not_in_record",
                            reason=(
                                f"Draft states payment_status='{stated}', but authoritative record "
                                f"has payment_status='{auth_status}'."
                            ),
                        )
                    )

            if _PAYMENT_CONFIRMED_RE.search(clause) and (auth_status != "paid" or not auth_ref_str):
                checks.append(
                    FactClaimCheck(
                        claim_type="payment_confirmation",
                        excerpt=clause[:280],
                        claimed_value="payment_confirmed",
                        expected_field="payment_status",
                        expected_value=auth_status,
                        status="not_in_record",
                        reason=(
                            f"Draft confirms payment completion while payment_status='{auth_status}' "
                            f"and masked_reference='{auth_ref_str or 'null'}'."
                        ),
                    )
                )

        # 2f. Date attribution checks
        dates_here = _extract_dates_in_clause(clause, default_year=default_year)
        if dates_here and not is_customer_quote:
            has_updated_trigger = bool(_RECORD_UPDATED_TRIGGER_RE.search(clause))
            has_last_pay_trigger = bool(_LAST_PAYMENT_TRIGGER_RE.search(clause))
            has_due_trigger = bool(_DUE_DATE_TRIGGER_RE.search(clause))

            # If a single clause states both record fields clearly (e.g., "due_date is X and
            # last_payment_date is Y"), avoid mixing targets by splitting around triggers or assigning
            # each date to its nearest preceding trigger!
            if sum([has_updated_trigger, has_last_pay_trigger, has_due_trigger]) == 1:
                for parsed_d, raw_d in dates_here:
                    if has_updated_trigger:
                        _check_date_field(
                            checks, "record_updated_at", "record_updated_at", updated_d, parsed_d, raw_d, clause, date_fields
                        )
                    elif has_last_pay_trigger:
                        _check_date_field(
                            checks, "last_payment_date", "last_payment_date", last_pay_d, parsed_d, raw_d, clause, date_fields
                        )
                    elif has_due_trigger:
                        _check_date_field(
                            checks, "due_date", "due_date", due_d, parsed_d, raw_d, clause, date_fields
                        )
            elif sum([has_updated_trigger, has_last_pay_trigger, has_due_trigger]) > 1:
                # Multiple explicit date triggers in the same clause -> check each date against nearest preceding trigger
                triggers: list[tuple[int, str, str, date | None]] = []
                for trig_re, ctype, fname, exp_d in (
                    (_RECORD_UPDATED_TRIGGER_RE, "record_updated_at", "record_updated_at", updated_d),
                    (_LAST_PAYMENT_TRIGGER_RE, "last_payment_date", "last_payment_date", last_pay_d),
                    (_DUE_DATE_TRIGGER_RE, "due_date", "due_date", due_d),
                ):
                    for tm in trig_re.finditer(clause):
                        triggers.append((tm.start(), ctype, fname, exp_d))
                triggers.sort(key=lambda t: t[0])

                for parsed_d, raw_d in dates_here:
                    pos = clause.find(raw_d)
                    preceding = [t for t in triggers if t[0] <= pos]
                    chosen = preceding[-1] if preceding else triggers[0]
                    _check_date_field(
                        checks, chosen[1], chosen[2], chosen[3], parsed_d, raw_d, clause, date_fields
                    )
            else:
                # Calendar date asserted in a non-customer sentence without explicit field context:
                # block if it does not correspond to any known date in the loan record.
                known_dates = {d for d in date_fields.values() if d is not None}
                for parsed_d, raw_d in dates_here:
                    if parsed_d not in known_dates:
                        checks.append(
                            FactClaimCheck(
                                claim_type="generic_date",
                                excerpt=clause[:280],
                                claimed_value=raw_d,
                                expected_field="due_date|last_payment_date|record_updated_at",
                                expected_value=", ".join(
                                    f"{k}={v.isoformat()}" for k, v in date_fields.items() if v is not None
                                ),
                                status="unverifiable_conservatively_blocked",
                                reason=(
                                    f"Unattributed date '{raw_d}' ({parsed_d.isoformat()}) does not match any "
                                    "date in the authoritative loan record."
                                ),
                            )
                        )

    failure_reasons: list[str] = []
    seen_reasons: set[str] = set()
    for chk in checks:
        if chk.status != "valid_attributed" and chk.reason not in seen_reasons:
            seen_reasons.add(chk.reason)
            failure_reasons.append(chk.reason)

    return FactValidationResult(
        passed=len(failure_reasons) == 0,
        checks=checks,
        failure_reasons=failure_reasons,
        warnings=warnings,
    )


def summarize_fact_validation(result: FactValidationResult) -> dict[str, int]:
    """Return deterministic count breakdown across validation verdict categories."""
    counts: dict[str, int] = {
        "valid_attributed": 0,
        "wrong_field_attribution": 0,
        "not_in_record": 0,
        "unverifiable_conservatively_blocked": 0,
    }
    for chk in result.checks:
        counts[chk.status] = counts.get(chk.status, 0) + 1
    return counts


__all__ = [
    "build_verified_loan_facts",
    "format_verified_facts_for_prompt",
    "summarize_fact_validation",
    "validate_draft_financial_facts",
]
