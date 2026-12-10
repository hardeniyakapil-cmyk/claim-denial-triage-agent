import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from triage_agent.agent import ClaimTriageAgent
from triage_agent.schemas import TriageResult


def _load_existing_line_ids(output_path: Path) -> set[str]:
    """Read already-processed line_ids from a JSONL file so batch runs can resume safely."""
    completed: set[str] = set()
    if not output_path.exists():
        return completed

    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
                if "line_id" in record:
                    completed.add(str(record["line_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def run_batch_triage(
    agent: ClaimTriageAgent,
    output_path: Path,
    limit: int | None = None,
    delay_seconds: float = 0.5,
    resume: bool = True,
) -> dict[str, Any]:
    """Triage all OPEN claim lines and stream results to a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    open_claims = agent.repo.get_open_claims()
    if limit is not None:
        open_claims = open_claims[:limit]

    completed_ids = _load_existing_line_ids(output_path) if resume else set()
    mode = "a" if (resume and output_path.exists()) else "w"

    action_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    processed_now = 0
    skipped = 0
    errors = 0
    total = len(open_claims)

    with output_path.open(mode, encoding="utf-8") as out_file:
        for idx, claim in enumerate(open_claims, start=1):
            if claim.line_id in completed_ids:
                skipped += 1
                continue

            try:
                result = agent.triage_line(claim.line_id)
            except Exception as exc:
                errors += 1
                result = TriageResult(
                    line_id=claim.line_id,
                    action=None,
                    deadline=None,
                    status="NEEDS_REVIEW",
                    reason=f"Runtime error during batch triage ({exc}); escalate for manual review.",
                    citations=[],
                )

            out_file.write(result.model_dump_json() + "\n")
            out_file.flush()

            action_counts[str(result.action)] += 1
            status_counts[result.status] += 1
            processed_now += 1

            print(
                f"[{idx}/{total}] {result.line_id} -> action={result.action} "
                f"| deadline={result.deadline} | status={result.status}",
                flush=True,
            )

            if delay_seconds > 0 and idx < total:
                time.sleep(delay_seconds)

    return {
        "output_path": str(output_path),
        "total_target": total,
        "processed_now": processed_now,
        "skipped_resumed": skipped,
        "errors": errors,
        "actions": dict(action_counts),
        "statuses": dict(status_counts),
    }