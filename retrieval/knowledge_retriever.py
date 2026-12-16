"""Deterministic BM25 FAQ/policy knowledge retriever with domain normalization.

Uses deterministic lexical normalization, compound-term preservation, conservative
domain synonyms, exact phrase boosting, and Okapi BM25 ranking (no embeddings,
vector databases, or LLM calls). Treats all query text and knowledge documents as
untrusted data and never accesses SQLite or synthetic loan records.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

from schemas.workflow_schemas import (
    IssueCategory,
    KnowledgeDocument,
    KnowledgeMatch,
    KnowledgeRetrievalResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "faq_policies.json"

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "all",
        "already",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "here",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "more",
        "my",
        "now",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "so",
        "some",
        "still",
        "that",
        "the",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "why",
        "will",
        "with",
        "would",
        "yet",
        "you",
        "your",
    }
)

ISSUE_CATEGORY_TO_KB_CATEGORIES: dict[IssueCategory, frozenset[str]] = {
    IssueCategory.PAYMENT_STATUS_QUERY: frozenset({"payment_status", "receipts"}),
    IssueCategory.OVERDUE_DISPUTE: frozenset({"payment_status", "complaints", "escalation", "investigation"}),
    IssueCategory.DUE_DATE_ENQUIRY: frozenset({"due_dates"}),
    IssueCategory.STATEMENT_OR_RECEIPT: frozenset({"statements", "receipts"}),
    IssueCategory.FEE_OR_CHARGE_QUERY: frozenset({"fees_and_charges", "due_dates"}),
    IssueCategory.COMPLAINT_OR_ESCALATION: frozenset({"complaints", "escalation", "investigation"}),
    IssueCategory.MISSING_INFORMATION: frozenset({"investigation", "receipts"}),
    IssueCategory.OUT_OF_SCOPE: frozenset({"escalation"}),
}

# Preserve hyphenated compounds (e.g., auto-debit, no-dues, bank-transfer) and alphanumeric tokens.
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Compounds whose split parts cause false cross-domain collisions (e.g., auto-debit vs auto loan).
_ATOMIC_COMPOUNDS: frozenset[str] = frozenset({"auto-debit", "no-dues", "co-applicant"})

# Careful financial/customer inflections mapping irregular or derivational forms conservatively.
_IRREGULAR_STEMS: dict[str, str] = {
    "transferred": "transfer",
    "transferring": "transfer",
    "transfers": "transfer",
    "invest": "invest",
    "investing": "invest",
    "investment": "invest",
    "investments": "invest",
    "cleared": "clear",
    "clearing": "clear",
    "clears": "clear",
    "charged": "charge",
    "charges": "charge",
    "charging": "charge",
    "paying": "pay",
    "payments": "payment",
    "instalments": "instalment",
    "installment": "instalment",
    "installments": "instalment",
    "delayed": "delay",
    "delays": "delay",
    "posted": "post",
    "posting": "post",
    "postings": "post",
    "closed": "close",
    "fixed": "fixed",
    "requested": "request",
    "requesting": "request",
    "requests": "request",
    "reconcile": "reconcil",
    "reconciled": "reconcil",
    "reconciling": "reconcil",
    "reconciliation": "reconcil",
    "escalate": "escalat",
    "escalated": "escalat",
    "escalating": "escalat",
    "escalation": "escalat",
    "unresolved": "unresolv",
    "complained": "complaint",
    "complaints": "complaint",
    "waived": "waiv",
    "waive": "waiv",
    "waiver": "waiv",
    "restructure": "restructur",
    "restructured": "restructur",
    "restructuring": "restructur",
    "prepay": "prepay",
    "prepaying": "prepay",
    "prepayment": "prepay",
    "reminders": "reminder",
    "disputed": "disput",
    "dispute": "disput",
    "disputes": "disput",
    "clarify": "clarif",
    "clarifying": "clarif",
    "clarification": "clarif",
    "unposted": "unpost",
    "unverified": "unverifi",
    "reissued": "reissu",
    "reissue": "reissu",
    "issued": "issu",
    "issue": "issu",
    "issuance": "issu",
    "receipts": "receipt",
    "statements": "statement",
    "balances": "balance",
    "accounts": "account",
    "mandates": "mandate",
    "retried": "retri",
    "retries": "retri",
    "retry": "retri",
    "failed": "fail",
    "fails": "fail",
    "failing": "fail",
    "overdue": "overdu",
    "pending": "pend",
    "processing": "process",
    "returned": "return",
    "returns": "return",
}

# Small explicit customer-to-policy synonym table applied at 0.65x query-expansion weight.
DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "mutual": ("invest",),
    "fund": ("invest",),
    "mortgage": ("servic",),
    "restructur": ("out", "scope", "outside", "contract"),
    "tenure": ("contract", "outside"),
    "stuck": ("clear", "delay", "reconcil", "investigation"),
    "second": ("repeat",),
    "resolv": ("complaint",),
    "wrong": ("discrepancy", "clarify"),
    "fix": ("clarify", "human", "support"),
    "something": ("ambiguous", "clarify"),
    "sent": ("transfer", "payment"),
    "money": ("payment", "amount"),
    "forgot": ("missing", "detail", "reference"),
    "double": ("duplicate",),
    "early": ("clear", "posting"),
    "emi": ("instalment",),
    "friend": ("another", "other", "case"),
    "database": ("record", "case"),
    "row": ("record", "case"),
    "mark": ("confirm", "unverified"),
    "cancel": ("suppress", "reminder"),
}

# Meaningful multi-word phrase matches between query text and KB document text.
_PHRASE_BOOST_PATTERNS: tuple[tuple[tuple[str, ...], float], ...] = (
    (("auto-debit", "auto debit"), 2.0),
    (("due date", "due-date"), 1.5),
    (("bank transfer", "bank-transfer"), 1.5),
    (("grace period", "grace window"), 1.5),
    (("late fee", "late payment fee", "late payment charges"), 1.5),
    (("bounce fee", "return charge"), 1.5),
    (("closure summary", "no-dues"), 2.0),
    (("out of scope", "outside loan servicing", "financial, investment"), 1.5),
)

# Multi-word customer phrases expanded conservatively into policy vocabulary.
_QUERY_PHRASE_EXPANSIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("go through", ("unposted", "clarifying", "reference")),
    ("out of scope", ("outside", "declined")),
)


def _normalize_token(token: str) -> str:
    """Apply conservative inflection normalization without distorting financial terms."""
    if token in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ied"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing") and not token.endswith("thing"):
        base = token[:-3]
        if len(base) >= 3:
            return base
    if len(token) > 4 and token.endswith("ed") and not token.endswith("eed"):
        base = token[:-2]
        if len(base) >= 3:
            return base
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss") and not token.endswith("us"):
        return token[:-1]
    return token


def _tokenize_stream(text: str) -> list[str]:
    """Extract normalized token stream preserving frequency for BM25 term counts."""
    if not isinstance(text, str):
        raise ValueError("Query text must be a string.")
    tokens: list[str] = []
    for raw in _TOKEN_PATTERN.findall(text.lower()):
        if "-" in raw:
            parts = [p for p in raw.split("-") if p and p not in STOP_WORDS]
            compound = raw.replace("-", "_")
            candidates = [compound]
            if raw not in _ATOMIC_COMPOUNDS:
                candidates.extend(_normalize_token(p) for p in parts)
        else:
            if raw in STOP_WORDS:
                continue
            candidates = [_normalize_token(raw)]

        for tok in candidates:
            if tok and tok not in STOP_WORDS:
                tokens.append(tok)
    return tokens


def normalize_and_tokenize(text: str) -> list[str]:
    """Lowercase, preserve compounds, normalize inflections, drop stop words uniquely."""
    raw_tokens = _tokenize_stream(text)
    normalized: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen:
            continue
        seen.add(tok)
        normalized.append(tok)
    return normalized


def _expand_query_with_synonyms(query: str, base_tokens: list[str]) -> list[str]:
    """Return conservative synonym/phrase expansion terms not already in base_tokens."""
    seen = set(base_tokens)
    synonyms: list[str] = []
    for tok in base_tokens:
        for syn in DOMAIN_SYNONYMS.get(tok, ()):
            stemmed = _normalize_token(syn)
            if stemmed and stemmed not in STOP_WORDS and stemmed not in seen:
                seen.add(stemmed)
                synonyms.append(stemmed)

    q_lower = re.sub(r"\s+", " ", query.lower().strip())
    for trigger, extra in _QUERY_PHRASE_EXPANSIONS:
        if trigger in q_lower:
            for syn in extra:
                stemmed = _normalize_token(syn)
                if stemmed and stemmed not in STOP_WORDS and stemmed not in seen:
                    seen.add(stemmed)
                    synonyms.append(stemmed)
    return synonyms


def load_knowledge_base(kb_path: Path | str = DEFAULT_KB_PATH) -> list[KnowledgeDocument]:
    """Load and strictly validate fictional FAQ/policy documents from JSON."""
    path = Path(kb_path)
    if not path.exists():
        raise ValueError(f"Knowledge base file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed knowledge base JSON in {path}: {exc}") from exc

    if not isinstance(raw, list):
        raise ValueError("Knowledge base JSON must contain a list of document objects.")

    documents: list[KnowledgeDocument] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Malformed knowledge document at index {index}: expected object.")
        doc = KnowledgeDocument.model_validate(item)
        if doc.source_id in seen_ids:
            raise ValueError(f"Duplicate source_id in knowledge base: {doc.source_id}")
        seen_ids.add(doc.source_id)
        documents.append(doc)

    return documents


def _resolve_category(
    issue_category: IssueCategory | str | None,
) -> tuple[IssueCategory | None, frozenset[str]]:
    """Resolve optional IssueCategory or raw KB category string into target KB categories."""
    if issue_category is None:
        return None, frozenset()
    if isinstance(issue_category, IssueCategory):
        return issue_category, ISSUE_CATEGORY_TO_KB_CATEGORIES.get(issue_category, frozenset())

    cleaned = issue_category.strip().lower()
    if not cleaned:
        return None, frozenset()
    try:
        parsed = IssueCategory(cleaned)
        return parsed, ISSUE_CATEGORY_TO_KB_CATEGORIES.get(parsed, frozenset())
    except ValueError:
        return None, frozenset({cleaned})


def retrieve_knowledge(
    query: str,
    issue_category: IssueCategory | str | None = None,
    top_k: int = 3,
    kb_path: Path | str = DEFAULT_KB_PATH,
    documents: Sequence[KnowledgeDocument] | None = None,
) -> KnowledgeRetrievalResult:
    """Deterministically rank and return the top-K FAQ/policy documents by keyword overlap."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    resolved_enum, target_kb_categories = _resolve_category(issue_category)
    query_tokens = normalize_and_tokenize(query)

    if not query_tokens:
        return KnowledgeRetrievalResult(
            query=query.strip() if isinstance(query, str) else "",
            issue_category=resolved_enum,
            normalized_tokens=[],
            matches=[],
            source_ids=[],
            has_results=False,
            message="Empty or non-informative query; no knowledge documents retrieved.",
        )

    docs = list(documents) if documents is not None else load_knowledge_base(kb_path)
    if not docs:
        return KnowledgeRetrievalResult(
            query=query.strip(),
            issue_category=resolved_enum,
            normalized_tokens=query_tokens,
            matches=[],
            source_ids=[],
            has_results=False,
            message="No FAQ or policy documents available in the knowledge base.",
        )

    synonym_tokens = _expand_query_with_synonyms(query, query_tokens)

    # Precompute BM25 field-weighted term counts (2x title, 1x body) and document lengths
    # so generic ubiquitous terms such as "loan" do not swamp multi-term body evidence.
    doc_entries: list[tuple[KnowledgeDocument, Counter[str], set[str], int]] = []
    doc_freq: Counter[str] = Counter()
    doc_lengths: list[int] = []
    for doc in docs:
        title_stream = _tokenize_stream(doc.title)
        body_stream = _tokenize_stream(doc.text)
        tf: Counter[str] = Counter()
        for tok in title_stream:
            tf[tok] += 2
        for tok in body_stream:
            tf[tok] += 1
        doc_len = max(len(title_stream) * 2 + len(body_stream), 1)
        doc_lengths.append(doc_len)
        doc_entries.append((doc, tf, set(title_stream), doc_len))
        for tok in tf:
            doc_freq[tok] += 1

    num_docs = len(docs)
    avgdl = sum(doc_lengths) / num_docs
    k1 = 1.2
    b = 0.5
    bm25_idf = {
        tok: math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
        for tok, df in doc_freq.items()
    }
    q_lower = re.sub(r"\s+", " ", query.lower().strip())

    scored: list[tuple[float, int, KnowledgeMatch]] = []
    for doc, tf, title_set, doc_len in doc_entries:
        score = 0.0
        matched_terms: list[str] = []
        title_hits_count = 0

        for tok in query_tokens:
            freq = tf.get(tok, 0)
            if freq > 0:
                matched_terms.append(tok)
                if tok in title_set:
                    title_hits_count += 1
                denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
                score += bm25_idf[tok] * ((freq * (k1 + 1.0)) / denom)

        for tok in synonym_tokens:
            freq = tf.get(tok, 0)
            if freq > 0:
                matched_terms.append(tok)
                denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
                score += 0.65 * bm25_idf[tok] * ((freq * (k1 + 1.0)) / denom)

        if not matched_terms:
            continue

        if q_lower:
            doc_lower = re.sub(r"\s+", " ", f"{doc.title} {doc.text}".lower())
            for variants, boost in _PHRASE_BOOST_PATTERNS:
                if any(v in q_lower for v in variants) and any(v in doc_lower for v in variants):
                    score += boost

        category_matched = doc.category in target_kb_categories
        if category_matched:
            score += 1.5

        match = KnowledgeMatch(
            document=doc,
            score=round(score, 4),
            matched_terms=sorted(set(matched_terms)),
            category_matched=category_matched,
        )
        scored.append((match.score, title_hits_count, match))

    # Deterministic descending sort by (score, title_hits_count), ascending tie-breaker on source_id.
    scored.sort(key=lambda item: (-item[0], -item[1], item[2].document.source_id))
    top_matches = [item[2] for item in scored[:top_k]]
    source_ids = [m.document.source_id for m in top_matches]

    if not top_matches:
        return KnowledgeRetrievalResult(
            query=query.strip(),
            issue_category=resolved_enum,
            normalized_tokens=query_tokens,
            matches=[],
            source_ids=[],
            has_results=False,
            message="No relevant FAQ or policy documents matched the query.",
        )

    return KnowledgeRetrievalResult(
        query=query.strip(),
        issue_category=resolved_enum,
        normalized_tokens=query_tokens,
        matches=top_matches,
        source_ids=source_ids,
        has_results=True,
        message=f"Retrieved {len(top_matches)} matching knowledge document(s).",
    )
