import json
from datetime import date
from typing import Any

from triage_agent.data_loader import DenialRepository
from triage_agent.kb_loader import KnowledgeBase
from triage_agent.rules import calculate_deadline
from triage_agent.schemas import ActionType

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_claim_line",
            "description": "Fetch full details of a denied claim line by line_id from denials.csv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "line_id": {
                        "type": "string",
                        "description": "Claim line identifier, e.g. DL-0142",
                    }
                },
                "required": ["line_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_claim_history",
            "description": (
                "Fetch all rows in denials.csv that share the same claim_id. "
                "Useful to inspect related lines, prior resolutions, or duplicate claims."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "claim_id": {
                        "type": "string",
                        "description": "Parent claim identifier, e.g. CLM-00123",
                    }
                },
                "required": ["claim_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_payer",
            "description": (
                "Resolve a remittance payer name or alias to its canonical payer record "
                "(payer_id, legal name, appeal window, window_type, timely filing days)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "payer_name": {
                        "type": "string",
                        "description": "Payer name exactly as it appears on the claim line.",
                    }
                },
                "required": ["payer_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_carc_rarc",
            "description": (
                "Look up the CARC (and optional RARC) entry in kb/carc_rarc_reference.md "
                "along with house default actions and exact citation anchors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "carc": {
                        "type": "string",
                        "description": "Claim Adjustment Reason Code, e.g. '50' or '197'",
                    },
                    "rarc": {
                        "type": "string",
                        "description": "Optional Remittance Advice Remark Code, e.g. 'M15' or 'MA130'",
                    },
                },
                "required": ["carc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_payer_policy",
            "description": (
                "Retrieve the payer policy document in effect for a given payer_id and date of service (dos). "
                "Automatically selects the right policy version (e.g., Bluebonnet v1 vs v2)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "payer_id": {
                        "type": "string",
                        "description": "Canonical payer_id from resolve_payer, e.g. PYR-101",
                    },
                    "dos": {
                        "type": "string",
                        "description": "Date of service in ISO format YYYY-MM-DD",
                    },
                },
                "required": ["payer_id", "dos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_deadline",
            "description": (
                "Deterministically calculate the last valid date (ISO YYYY-MM-DD) for an action "
                "(APPEAL or CORRECT_AND_RESUBMIT), accounting for business days and plan holidays, "
                "and report whether the window is still open as of the queue export date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "line_id": {
                        "type": "string",
                        "description": "Claim line identifier",
                    },
                    "action": {
                        "type": "string",
                        "enum": [
                            "CORRECT_AND_RESUBMIT",
                            "APPEAL",
                            "WRITE_OFF_REQUEST",
                            "NO_ACTION",
                        ],
                        "description": "Candidate triage action",
                    },
                },
                "required": ["line_id", "action"],
            },
        },
    },
]


class TriageToolbox:
    """Executes structured tool calls against DenialRepository, KnowledgeBase, and rules."""

    def __init__(
        self,
        repo: DenialRepository,
        kb: KnowledgeBase,
        as_of_date: date,
    ) -> None:
        self.repo = repo
        self.kb = kb
        self.as_of_date = as_of_date

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Run a named tool and return a JSON string for the LLM tool message."""
        handlers = {
            "get_claim_line": self._get_claim_line,
            "get_claim_history": self._get_claim_history,
            "resolve_payer": self._resolve_payer,
            "lookup_carc_rarc": self._lookup_carc_rarc,
            "get_payer_policy": self._get_payer_policy,
            "compute_deadline": self._compute_deadline,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})

        try:
            result = handler(**arguments)
            return json.dumps(result, default=str)
        except Exception as exc:
            return json.dumps({"error": f"Tool '{tool_name}' failed: {exc}"})

    def _get_claim_line(self, line_id: str) -> dict[str, Any]:
        claim = self.repo.get_claim(line_id)
        if claim is None:
            return {"error": f"Claim line '{line_id}' not found."}
        return claim.model_dump(mode="json")

    def _get_claim_history(self, claim_id: str) -> dict[str, Any]:
        lines = self.repo.get_claim_history(claim_id)
        return {
            "claim_id": claim_id,
            "lines": [line.model_dump(mode="json") for line in lines],
        }

    def _resolve_payer(self, payer_name: str) -> dict[str, Any]:
        payer = self.repo.resolve_payer(payer_name)
        if payer is None:
            return {"error": f"No payer matched '{payer_name}'."}
        return payer.model_dump(mode="json")

    def _lookup_carc_rarc(self, carc: str, rarc: str | None = None) -> dict[str, Any]:
        carc_text, carc_citation = self.kb.lookup_carc(carc)
        rarc_text, rarc_citation = self.kb.lookup_rarc(rarc)
        return {
            "carc": carc,
            "known_carc": carc_text is not None,
            "carc_entry": carc_text,
            "carc_citation": carc_citation,
            "rarc": rarc,
            "rarc_entry": rarc_text,
            "rarc_citation": rarc_citation,
        }

    def _get_payer_policy(self, payer_id: str, dos: str) -> dict[str, Any]:
        dos_date = date.fromisoformat(dos)
        policy = self.kb.get_payer_policy(payer_id, dos_date)
        if policy is None:
            return {"error": f"No policy found for payer_id='{payer_id}'."}
        return {
            "payer_id": policy.payer_id,
            "citation_path": policy.citation_path,
            "content": policy.content,
        }

    def _compute_deadline(self, line_id: str, action: ActionType) -> dict[str, Any]:
        claim = self.repo.get_claim(line_id)
        if claim is None:
            return {"error": f"Claim line '{line_id}' not found."}

        payer = self.repo.resolve_payer(claim.payer_name)
        if payer is None:
            return {"error": f"Could not resolve payer '{claim.payer_name}'."}

        policy = self.kb.get_payer_policy(payer.payer_id, claim.dos)
        holidays = policy.holidays if policy else frozenset()
        deadline = calculate_deadline(action, claim, payer, holidays)

        return {
            "line_id": line_id,
            "action": action,
            "as_of_date": self.as_of_date.isoformat(),
            "deadline": deadline.isoformat() if deadline else None,
            "is_expired": (deadline < self.as_of_date) if deadline else False,
        }