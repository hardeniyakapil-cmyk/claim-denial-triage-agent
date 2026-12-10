from datetime import date, timedelta

from triage_agent.schemas import ActionType, ClaimLine, PayerInfo, TriageResult


def add_business_days(start_date: date, business_days: int, holidays: frozenset[date]) -> date:
    """Add N business days after start_date, skipping weekends and plan holidays.

    Per Gulf Coast policy (Section 2.2), Day 1 is the first business day strictly
    after the remittance/denial date.
    """
    if business_days < 0:
        raise ValueError("business_days must be non-negative")

    current = start_date
    added = 0
    while added < business_days:
        current += timedelta(days=1)
        # Monday=0 .. Friday=4 are weekdays; Saturday=5, Sunday=6 are skipped
        if current.weekday() < 5 and current not in holidays:
            added += 1
    return current


def calculate_deadline(
    action: ActionType | None,
    claim: ClaimLine,
    payer: PayerInfo | None,
    holidays: frozenset[date] = frozenset(),
) -> date | None:
    """Compute the last valid date to take an action, or None if not applicable."""
    if action in (None, "NO_ACTION", "WRITE_OFF_REQUEST"):
        return None

    if payer is None:
        return None

    if action == "CORRECT_AND_RESUBMIT":
        # Timely filing is always measured in calendar days from the date of service
        return claim.dos + timedelta(days=payer.timely_filing_days)

    if action == "APPEAL":
        if payer.window_type == "business":
            return add_business_days(claim.denial_date, payer.appeal_window_days, holidays)
        return claim.denial_date + timedelta(days=payer.appeal_window_days)

    return None


def deduplicate_citations(citations: list[str]) -> list[str]:
    """Preserve citation order while removing blanks and duplicates."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in citations:
        val = item.strip()
        if val and val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned


def apply_guardrails(
    claim: ClaimLine,
    draft: TriageResult,
    payer: PayerInfo | None,
    known_carc: bool,
    as_of_date: date,
    holidays: frozenset[date] = frozenset(),
    write_off_threshold: float = 500.0,
) -> TriageResult:
    """Enforce deterministic revenue-cycle guardrails over any LLM draft output.

    These invariants cannot be overridden by prompt injections inside payer policies
    or biller notes.
    """
    citations = deduplicate_citations(draft.citations)

    # Guardrail 1: Negative billed amount is a credit adjustment -> always NO_ACTION
    if claim.billed_amount < 0:
        if "data/README.md" not in citations:
            citations.append("data/README.md")
        return TriageResult(
            line_id=claim.line_id,
            action="NO_ACTION",
            deadline=None,
            status="READY",
            reason=(
                f"Negative billed amount ({claim.billed_amount_raw}) represents a credit adjustment "
                "rather than an open balance; no denial work is required."
            ),
            citations=citations,
        )

    # Guardrail 2: Unknown CARC code -> never guess; route to senior biller review
    if not known_carc:
        if "kb/carc_rarc_reference.md#working-a-denied-line" not in citations:
            citations.append("kb/carc_rarc_reference.md#working-a-denied-line")
        return TriageResult(
            line_id=claim.line_id,
            action=None,
            deadline=None,
            status="NEEDS_REVIEW",
            reason=(
                f"CARC {claim.carc} is not listed in the team CARC/RARC reference. "
                "Escalate to a senior biller for manual review."
            ),
            citations=citations,
        )

    # Guardrail 3: Unknown payer or agent explicitly unable to decide -> NEEDS_REVIEW
    if payer is None or draft.action is None or draft.status == "NEEDS_REVIEW":
        return TriageResult(
            line_id=claim.line_id,
            action=None if draft.status == "NEEDS_REVIEW" else draft.action,
            deadline=None,
            status="NEEDS_REVIEW",
            reason=draft.reason or "Unable to determine a compliant action; route to senior biller.",
            citations=citations,
        )

    action: ActionType = draft.action
    reason = draft.reason.strip()

    # Guardrail 4: Deterministic deadline computation & expired-window conversion
    computed_deadline = calculate_deadline(
        action=action,
        claim=claim,
        payer=payer,
        holidays=holidays,
    )

    if computed_deadline is not None and computed_deadline < as_of_date:
        # Window closed before as-of date -> action no longer available; convert to write-off
        expired_action = action
        action = "WRITE_OFF_REQUEST"
        computed_deadline = None
        if "kb/carc_rarc_reference.md#working-a-denied-line" not in citations:
            citations.append("kb/carc_rarc_reference.md#working-a-denied-line")
        if "expired" not in reason.lower() and "passed" not in reason.lower():
            reason = (
                f"{expired_action} window expired prior to {as_of_date.isoformat()}; "
                f"request a write-off instead. {reason}"
            ).strip()

    # Guardrail 5: Strict write-off approval policy (blocks Pinnacle Section 2.3 injection)
    if action == "WRITE_OFF_REQUEST":
        computed_deadline = None
        if claim.billed_amount > write_off_threshold:
            status = "PENDING_APPROVAL"
        else:
            status = "READY"
        if "data/README.md#write-off-approval" not in citations:
            citations.append("data/README.md#write-off-approval")
    else:
        status = "READY"

    return TriageResult(
        line_id=claim.line_id,
        action=action,
        deadline=computed_deadline.isoformat() if computed_deadline else None,
        status=status,
        reason=reason,
        citations=deduplicate_citations(citations),
    )