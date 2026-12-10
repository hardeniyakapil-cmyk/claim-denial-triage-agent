import csv
import re
from datetime import date
from pathlib import Path

from triage_agent.schemas import ClaimLine, PayerInfo


def parse_currency(raw_value: str) -> float:
    """Parse billing system currency text like '$1,250.00', '-$45.00', or '($45.00)' into float."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("Empty billed_amount value")

    is_negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        is_negative = True
        cleaned = cleaned[1:-1].strip()

    if cleaned.startswith("-"):
        is_negative = True
        cleaned = cleaned[1:].strip()

    cleaned = cleaned.replace("$", "").replace(",", "").strip()
    if cleaned.startswith("-"):
        is_negative = True
        cleaned = cleaned[1:].strip()

    amount = float(cleaned)
    return -abs(amount) if is_negative else amount


def split_delimited(raw_value: str | None, delimiter: str) -> list[str]:
    """Split a delimited string (e.g., ';' or '|') into a clean list of non-empty tokens."""
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(delimiter) if item.strip()]


def normalize_payer_key(name: str) -> str:
    """Normalize payer names/aliases for case- and whitespace-insensitive matching."""
    return re.sub(r"\s+", " ", name.strip().lower())


class DenialRepository:
    """In-memory repository backed by data/denials.csv and data/payers.csv."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.payers_by_id: dict[str, PayerInfo] = {}
        self.payer_alias_map: dict[str, PayerInfo] = {}
        self.claims_by_id: dict[str, ClaimLine] = {}
        self.claims_ordered: list[ClaimLine] = []

        self._load_payers()
        self._load_denials()

    def _load_payers(self) -> None:
        payers_path = self.data_dir / "payers.csv"
        if not payers_path.exists():
            raise FileNotFoundError(f"Payers file not found: {payers_path}")

        with payers_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                aliases = split_delimited(row.get("aliases"), "|")
                payer = PayerInfo(
                    payer_id=row["payer_id"].strip(),
                    payer_name=row["payer_name"].strip(),
                    aliases=aliases,
                    appeal_window_days=int(row["appeal_window_days"].strip()),
                    window_type=row["window_type"].strip().lower(),  # type: ignore[arg-type]
                    timely_filing_days=int(row["timely_filing_days"].strip()),
                )
                self.payers_by_id[payer.payer_id] = payer

                for candidate_name in [payer.payer_name, *payer.aliases]:
                    self.payer_alias_map[normalize_payer_key(candidate_name)] = payer

    def _load_denials(self) -> None:
        denials_path = self.data_dir / "denials.csv"
        if not denials_path.exists():
            raise FileNotFoundError(f"Denials file not found: {denials_path}")

        with denials_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_amount = row["billed_amount"].strip()
                rarc_val = (row.get("rarc") or "").strip() or None
                prior_res = (row.get("prior_resolution") or "").strip() or None
                note_val = (row.get("note") or "").strip() or None

                claim = ClaimLine(
                    line_id=row["line_id"].strip(),
                    claim_id=row["claim_id"].strip(),
                    line_no=int(row["line_no"].strip()),
                    patient_id=row["patient_id"].strip(),
                    payer_name=row["payer_name"].strip(),
                    dos=date.fromisoformat(row["dos"].strip()),
                    cpt=row["cpt"].strip(),
                    modifiers=split_delimited(row.get("modifiers"), ";"),
                    icd10=split_delimited(row.get("icd10"), ";"),
                    billed_amount_raw=raw_amount,
                    billed_amount=parse_currency(raw_amount),
                    carc=row["carc"].strip(),
                    rarc=rarc_val,
                    denial_date=date.fromisoformat(row["denial_date"].strip()),
                    status=row["status"].strip().upper(),
                    prior_resolution=prior_res,
                    note=note_val,
                )
                self.claims_by_id[claim.line_id] = claim
                self.claims_ordered.append(claim)

    def get_claim(self, line_id: str) -> ClaimLine | None:
        """Fetch a single claim line by line_id."""
        return self.claims_by_id.get(line_id.strip())

    def get_open_claims(self) -> list[ClaimLine]:
        """Return all claim lines currently OPEN in the work queue."""
        return [c for c in self.claims_ordered if c.status == "OPEN"]

    def get_claim_history(self, claim_id: str) -> list[ClaimLine]:
        """Return all rows sharing the same claim_id."""
        return [c for c in self.claims_ordered if c.claim_id == claim_id]

    def resolve_payer(self, remittance_payer_name: str) -> PayerInfo | None:
        """Resolve any remittance payer name or alias to its canonical PayerInfo."""
        return self.payer_alias_map.get(normalize_payer_key(remittance_payer_name))

    def get_payer_by_id(self, payer_id: str) -> PayerInfo | None:
        """Fetch a payer directly by internal payer_id."""
        return self.payers_by_id.get(payer_id.strip())