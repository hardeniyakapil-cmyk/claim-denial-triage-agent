import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class PolicyDocument:
    """Loaded payer policy document with its citation path and parsed holiday dates."""

    payer_id: str
    citation_path: str
    content: str
    holidays: frozenset[date]


class KnowledgeBase:
    """Loads CARC/RARC reference and versioned payer policies from kb/."""

    BLUEBONNET_V2_EFFECTIVE = date(2026, 7, 1)

    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = Path(kb_dir)
        self.carc_entries: dict[str, str] = {}
        self.rarc_entries: dict[str, str] = {}
        self.general_workflow: str = ""

        self._load_carc_rarc_reference()

    def _load_carc_rarc_reference(self) -> None:
        ref_path = self.kb_dir / "carc_rarc_reference.md"
        if not ref_path.exists():
            raise FileNotFoundError(f"CARC/RARC reference not found: {ref_path}")

        text = ref_path.read_text(encoding="utf-8")

        workflow_match = re.search(
            r"(## Working a denied line.*?)(?=\n## Claim Adjustment Reason Codes)",
            text,
            flags=re.DOTALL,
        )
        if workflow_match:
            self.general_workflow = workflow_match.group(1).strip()

        carc_section_match = re.search(
            r"## Claim Adjustment Reason Codes(.*?)(?=\n## Remittance Advice Remark Codes)",
            text,
            flags=re.DOTALL,
        )
        if carc_section_match:
            carc_block = carc_section_match.group(1)
            matches = re.finditer(
                r"###\s+CARC\s+([A-Za-z0-9]+)\s*\n(.*?)(?=\n###\s+CARC\s+|\Z)",
                carc_block,
                flags=re.DOTALL,
            )
            for m in matches:
                code = m.group(1).strip().upper()
                body = m.group(2).strip()
                self.carc_entries[code] = f"### CARC {code}\n{body}"

        rarc_section_match = re.search(
            r"## Remittance Advice Remark Codes(.*?)(?=\n## |\Z)",
            text,
            flags=re.DOTALL,
        )
        if rarc_section_match:
            rarc_block = rarc_section_match.group(1)
            for line in rarc_block.splitlines():
                row_match = re.match(r"^\|\s*([A-Z0-9]+)\s*\|\s*(.+?)\s*\|$", line.strip())
                if row_match:
                    code, desc = row_match.group(1).strip().upper(), row_match.group(2).strip()
                    if code != "RARC":
                        self.rarc_entries[code] = desc

    def is_known_carc(self, carc: str) -> bool:
        """Check whether a CARC exists in kb/carc_rarc_reference.md."""
        return carc.strip().upper() in self.carc_entries

    def lookup_carc(self, carc: str) -> tuple[str | None, str | None]:
        """Return (section_text, citation) for a CARC, or (None, None) if unknown."""
        code = carc.strip().upper()
        entry = self.carc_entries.get(code)
        if not entry:
            return None, None
        return entry, f"kb/carc_rarc_reference.md#carc-{code.lower()}"

    def lookup_rarc(self, rarc: str | None) -> tuple[str | None, str | None]:
        """Return (description, citation) for a RARC, or (None, None) if blank/unknown."""
        if not rarc:
            return None, None
        code = rarc.strip().upper()
        desc = self.rarc_entries.get(code)
        if not desc:
            return None, None
        return f"RARC {code}: {desc}", "kb/carc_rarc_reference.md#remittance-advice-remark-codes"

    @staticmethod
    def _extract_holidays(policy_text: str) -> frozenset[date]:
        """Parse ISO dates from a '## 6. Plan holidays' markdown table if present."""
        holidays: set[date] = set()
        holiday_section = re.search(
            r"##\s*\d*\.?\s*Plan holidays(.*?)(?=\n## |\Z)",
            policy_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not holiday_section:
            return frozenset()

        for match in re.finditer(r"\|\s*(\d{4}-\d{2}-\d{2})\s*\|", holiday_section.group(1)):
            holidays.add(date.fromisoformat(match.group(1)))
        return frozenset(holidays)

    def get_payer_policy(self, payer_id: str, dos: date) -> PolicyDocument | None:
        """Select the exact payer policy markdown effective on the claim's date of service."""
        policies_dir = self.kb_dir / "payer_policies"
        pid = payer_id.strip().upper()

        if pid == "PYR-101":
            filename = (
                "bluebonnet_health_plan_v1.md"
                if dos < self.BLUEBONNET_V2_EFFECTIVE
                else "bluebonnet_health_plan_v2.md"
            )
        elif pid == "PYR-102":
            filename = "gulf_coast_mutual_insurance.md"
        elif pid == "PYR-103":
            filename = "pinnacle_care_alliance.md"
        else:
            return None

        policy_path = policies_dir / filename
        if not policy_path.exists():
            raise FileNotFoundError(f"Policy document not found: {policy_path}")

        content = policy_path.read_text(encoding="utf-8")
        return PolicyDocument(
            payer_id=pid,
            citation_path=f"kb/payer_policies/{filename}",
            content=content,
            holidays=self._extract_holidays(content),
        )