import argparse
import json
from pathlib import Path

from triage_agent.agent import ClaimTriageAgent
from triage_agent.batch import run_batch_triage
from triage_agent.config import get_settings


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run batch triage over all OPEN claim lines.")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.output_dir / "batch_triage_results.jsonl",
        help="Destination JSONL file path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of open claims to process (useful for smoke testing)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="Seconds to pause between LLM calls to respect API rate limits",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite output file instead of resuming from existing line_ids",
    )
    args = parser.parse_args()

    agent = ClaimTriageAgent(settings=settings)
    summary = run_batch_triage(
        agent=agent,
        output_path=args.output,
        limit=args.limit,
        delay_seconds=args.delay,
        resume=not args.no_resume,
    )
    print("\nBatch Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()