import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from triage_agent.agent import ClaimTriageAgent
from triage_agent.config import get_settings


def _normalize_nullable(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in ("", "none", "null", "n/a"):
        return None
    return s


def _find_eval_file(eval_dir: Path) -> Path:
    candidates = sorted(
        p
        for p in eval_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jsonl", ".json", ".csv"}
    )
    if not candidates:
        raise FileNotFoundError(f"No .jsonl, .json, or .csv file found inside {eval_dir}")
    return candidates[0]


def _load_eval_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("rows", data.get("examples", []))
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported eval format: {path}")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate ClaimTriageAgent against labeled eval set.")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Path to labeled eval file (auto-detected inside EVAL_DIR if omitted)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of eval rows to run",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to pause between LLM calls",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=settings.output_dir / "eval_report.json",
        help="Where to write detailed evaluation report JSON",
    )
    args = parser.parse_args()

    eval_path = args.eval_file or _find_eval_file(settings.eval_dir)
    rows = _load_eval_rows(eval_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    sample_keys = set(rows[0].keys()) if rows else set()
    has_deadline = bool({"expected_deadline", "deadline"} & sample_keys)
    has_status = bool({"expected_status", "status"} & sample_keys)

    agent = ClaimTriageAgent(settings=settings)
    total = len(rows)
    action_ok = 0
    deadline_ok = 0
    status_ok = 0
    exact_ok = 0
    mismatches: list[dict[str, Any]] = []

    print(f"Evaluating {total} rows from {eval_path} using {settings.llm_model}...\n")

    for idx, row in enumerate(rows, start=1):
        line_id = str(row["line_id"]).strip()
        exp_action = _normalize_nullable(row.get("expected_action", row.get("action")))
        exp_deadline = (
            _normalize_nullable(row.get("expected_deadline", row.get("deadline")))
            if has_deadline
            else None
        )
        exp_status = (
            _normalize_nullable(row.get("expected_status", row.get("status")))
            if has_status
            else None
        )

        pred = agent.triage_line(line_id)

        # Support eval labels that encode unknown-CARC escalation as NEEDS_REVIEW or blank/None
        if exp_action == "NEEDS_REVIEW":
            a_match = pred.status == "NEEDS_REVIEW" and pred.action is None
        else:
            a_match = pred.action == exp_action

        d_match = (pred.deadline == exp_deadline) if has_deadline else True
        s_match = (pred.status == exp_status) if has_status else True
        all_match = a_match and d_match and s_match

        action_ok += int(a_match)
        deadline_ok += int(d_match)
        status_ok += int(s_match)
        exact_ok += int(all_match)

        tag = "PASS" if all_match else "MISS"
        extra = ""
        if has_deadline:
            extra += f" | deadline={pred.deadline} (exp {exp_deadline})"
        else:
            extra += f" | deadline={pred.deadline}"
        if has_status:
            extra += f" | status={pred.status} (exp {exp_status})"
        else:
            extra += f" | status={pred.status}"

        print(
            f"[{idx}/{total}] {tag} {line_id} | action={pred.action} (exp {exp_action}){extra}",
            flush=True,
        )

        if not all_match:
            mismatches.append(
                {
                    "line_id": line_id,
                    "expected": {
                        "action": exp_action,
                        **({"deadline": exp_deadline} if has_deadline else {}),
                        **({"status": exp_status} if has_status else {}),
                    },
                    "predicted": pred.model_dump(),
                }
            )

        if args.delay > 0 and idx < total:
            time.sleep(args.delay)

    metrics: dict[str, Any] = {
        "eval_file": str(eval_path),
        "model": settings.llm_model,
        "total": total,
        "action_accuracy": round(action_ok / total, 4) if total else 0.0,
        "exact_match_accuracy": round(exact_ok / total, 4) if total else 0.0,
        "mismatch_count": len(mismatches),
    }
    if has_deadline:
        metrics["deadline_accuracy"] = round(deadline_ok / total, 4) if total else 0.0
    if has_status:
        metrics["status_accuracy"] = round(status_ok / total, 4) if total else 0.0

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"metrics": metrics, "mismatches": mismatches}, indent=2),
        encoding="utf-8",
    )

    print("\n=== Evaluation Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nDetailed report saved to: {args.report}")


if __name__ == "__main__":
    main()