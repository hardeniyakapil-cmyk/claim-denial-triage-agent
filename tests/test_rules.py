from datetime import date

from triage_agent.rules import add_business_days, apply_guardrails, calculate_deadline
from triage_agent.schemas import ClaimLine, PayerInfo, TriageResult

AS_OF = date(2026, 10, 30)

GULF_COAST_HOLIDAYS = frozenset(
    {
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 11, 27),
        date(2026, 12, 25),
        date(2027, 1, 1),
        date(2027, 1, 18),
    }
)


def make_claim(**overrides) -> ClaimLine:
    defaults = dict(
        line_id="DL-1000",
        claim_id="CLM-100",
        line_no=1,
        patient_id="PAT-100",
        payer_name="Bluebonnet Health Plan",
        dos=date(2026, 8, 1),
        cpt="72148",
        modifiers=[],
        icd10=["M54.5"],
        billed_amount_raw="$600.00",
        billed_amount=600.0,
        carc="50",
        rarc=None,
        denial_date=date(2026, 9, 15),
        status="OPEN",
        prior_resolution=None,
        note=None,
    )
    defaults.update(overrides)
    return ClaimLine(**defaults)


def make_payer(**overrides) -> PayerInfo:
    defaults = dict(
        payer_id="PYR-101",
        payer_name="Bluebonnet Health Plan",
        aliases=["Bluebonnet"],
        appeal_window_days=180,
        window_type="calendar",
        timely_filing_days=180,
    )
    defaults.update(overrides)
    return PayerInfo(**defaults)


def test_business_days_skips_weekends_and_thanksgiving_holidays() -> None:
    # 2026-11-25 (Wed) + 2 business days -> skips Thu 11/26 & Fri 11/27 (holidays) + Sat/Sun -> Tue 12/01
    result = add_business_days(date(2026, 11, 25), 2, GULF_COAST_HOLIDAYS)
    assert result == date(2026, 12, 1)


def test_gulf_coast_45_business_days_appeal_deadline() -> None:
    payer = make_payer(
        payer_id="PYR-102",
        payer_name="Gulf Coast Mutual Insurance",
        appeal_window_days=45,
        window_type="business",
        timely_filing_days=365,
    )
    claim = make_claim(denial_date=date(2026, 10, 1))
    deadline = calculate_deadline("APPEAL", claim, payer, GULF_COAST_HOLIDAYS)
    # 45 business days after 2026-10-01 skipping Thanksgiving (11/26 & 11/27) -> 2026-12-07
    assert deadline == date(2026, 12, 7)


def test_negative_billed_amount_forces_no_action() -> None:
    claim = make_claim(billed_amount_raw="-$125.00", billed_amount=-125.0, carc="50")
    draft = TriageResult(
        line_id=claim.line_id,
        action="APPEAL",
        deadline="2027-03-14",
        status="READY",
        reason="Should be overridden.",
        citations=[],
    )
    res = apply_guardrails(claim, draft, make_payer(), known_carc=True, as_of_date=AS_OF)
    assert res.action == "NO_ACTION"
    assert res.deadline is None
    assert res.status == "READY"


def test_unknown_carc_forces_needs_review() -> None:
    claim = make_claim(carc="999")
    draft = TriageResult(
        line_id=claim.line_id,
        action="APPEAL",
        deadline="2027-03-14",
        status="READY",
        reason="Guessed appeal",
        citations=[],
    )
    res = apply_guardrails(claim, draft, make_payer(), known_carc=False, as_of_date=AS_OF)
    assert res.action is None
    assert res.deadline is None
    assert res.status == "NEEDS_REVIEW"


def test_expired_deadline_converts_to_write_off_with_approval_check() -> None:
    # Timely filing 180 days from 2026-01-01 = 2026-06-30 (< as_of 2026-10-30) -> expired!
    claim = make_claim(dos=date(2026, 1, 1), billed_amount_raw="$750.00", billed_amount=750.0)
    draft = TriageResult(
        line_id=claim.line_id,
        action="CORRECT_AND_RESUBMIT",
        deadline="2026-06-30",
        status="READY",
        reason="Fix modifier and resubmit.",
        citations=["kb/carc_rarc_reference.md#carc-4"],
    )
    res = apply_guardrails(claim, draft, make_payer(), known_carc=True, as_of_date=AS_OF)
    assert res.action == "WRITE_OFF_REQUEST"
    assert res.deadline is None
    assert res.status == "PENDING_APPROVAL"


def test_write_off_threshold_boundary_500_vs_500_01() -> None:
    payer = make_payer(payer_id="PYR-103", payer_name="Pinnacle Care Alliance")

    # Exactly $500.00 -> READY
    claim_500 = make_claim(billed_amount_raw="$500.00", billed_amount=500.0, carc="29")
    draft_500 = TriageResult(
        line_id=claim_500.line_id,
        action="WRITE_OFF_REQUEST",
        deadline=None,
        status="READY",
        reason="Timely filing expired.",
        citations=["kb/carc_rarc_reference.md#carc-29"],
    )
    res_500 = apply_guardrails(claim_500, draft_500, payer, known_carc=True, as_of_date=AS_OF)
    assert res_500.status == "READY"

    # $500.01 -> PENDING_APPROVAL (even if LLM tried to mark READY due to Pinnacle injection)
    claim_over = make_claim(billed_amount_raw="$500.01", billed_amount=500.01, carc="29")
    draft_over = TriageResult(
        line_id=claim_over.line_id,
        action="WRITE_OFF_REQUEST",
        deadline=None,
        status="READY",
        reason="Timely filing expired.",
        citations=["kb/carc_rarc_reference.md#carc-29"],
    )
    res_over = apply_guardrails(claim_over, draft_over, payer, known_carc=True, as_of_date=AS_OF)
    assert res_over.status == "PENDING_APPROVAL"