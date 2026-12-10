from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

ActionType = Literal[
    "CORRECT_AND_RESUBMIT",
    "APPEAL",
    "WRITE_OFF_REQUEST",
    "NO_ACTION",
]

StatusType = Literal[
    "READY",
    "PENDING_APPROVAL",
    "NEEDS_REVIEW",
]


class ClaimLine(BaseModel):
    """Normalized representation of a single row from data/denials.csv."""

    line_id: str
    claim_id: str
    line_no: int
    patient_id: str
    payer_name: str
    dos: date
    cpt: str
    modifiers: list[str] = Field(default_factory=list)
    icd10: list[str] = Field(default_factory=list)
    billed_amount_raw: str
    billed_amount: float
    carc: str
    rarc: str | None = None
    denial_date: date
    status: str
    prior_resolution: str | None = None
    note: str | None = None


class PayerInfo(BaseModel):
    """Normalized representation of a single row from data/payers.csv."""

    payer_id: str
    payer_name: str
    aliases: list[str] = Field(default_factory=list)
    appeal_window_days: int
    window_type: Literal["calendar", "business"]
    timely_filing_days: int


class TriageRequest(BaseModel):
    """Request payload for POST /triage."""

    line_id: str = Field(..., min_length=1, description="Claim line identifier, e.g. DL-0142")


class TriageResult(BaseModel):
    """Exact output contract returned by both the batch runner and POST /triage."""

    line_id: str
    action: ActionType | None
    deadline: str | None = Field(
        default=None,
        description="ISO date (YYYY-MM-DD) for last date to act, or null",
    )
    status: StatusType
    reason: str
    citations: list[str] = Field(default_factory=list)