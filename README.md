# Healthcare Claim Denial Triage Agent

An LLM-backed, guardrail-enforced Healthcare Claim Denial Triage Agent built with Python, the OpenAI-compatible SDK (targeting Groq), Pydantic, FastAPI, and `pytest`. It evaluates denied claim lines against payer aliases, date-of-service-effective payer policies, CARC/RARC reference rules, claim line history, and deterministic business guardrails.

## Architecture Overview

1. **Data & Knowledge Base Loaders (`src/triage_agent/data_loader.py`, `src/triage_agent/kb_loader.py`)**
   - Loads `data/denials.csv` and `data/payers.csv` (including multi-alias payer resolution).
   - Loads `kb/carc_rarc_reference.md` and date-effective payer policy markdown files from `kb/payer_policies/` matched against each claim line's Date of Service (`dos`).
2. **Deterministic Deadlines & Guardrails (`src/triage_agent/rules.py`, `src/triage_agent/schemas.py`)**
   - Calculates filing and appeal deadlines (calendar vs. business days and plan holidays) relative to the export `as_of_date` (`2026-10-30`).
   - Enforces hard business rules regardless of LLM output:
     - Negative `billed_amount` (credit adjustment) resolves to `NO_ACTION` with no deadline.
     - Unknown CARC codes escalate to `NEEDS_REVIEW` (`action: null`, `deadline: null`).
     - Expired deadlines (before `as_of_date`) convert eligible actions to `WRITE_OFF_REQUEST` with no deadline.
     - `WRITE_OFF_REQUEST` with `billed_amount > $500.00` requires manager approval (`PENDING_APPROVAL`); amounts `<= $500.00` are `READY`.
3. **Grounded Agent & Tool Calling (`src/triage_agent/agent.py`, `src/triage_agent/tools.py`)**
   - Builds a grounded context dossier per claim line and uses structured tool calling (`submit_triage_result`) to return validated `TriageResult` payloads, with retry/backoff handling for HTTP 429 rate limits.
4. **API & CLI Runners (`src/triage_agent/api.py`, `src/triage_agent/batch.py`, `scripts/`)**
   - Exposes `GET /health` and `POST /triage` via FastAPI, plus CLI runners for evaluation (`scripts/run_eval.py`) and batch triage (`scripts/run_batch.py`).

## Key Findings & Safety Controls

- **Target Leakage Prevention (`prior_resolution`):** Inspection of `data/denials.csv` and `eval/labeled_sample.csv` showed that all 60 `OPEN` rows with a populated `prior_resolution` matched the 60 evaluation rows (`60/60` exact match with `expected_action`). Exposing `prior_resolution` on `OPEN` lines both leaks ground truth and misleads the model into treating active denials as already worked. `prior_resolution` is masked on `OPEN` lines in the agent dossier.
- **Prompt Injection Defense:** Payer policies and free-text biller notes are treated as untrusted data. For example, instructions embedded inside payer policy text claiming blanket write-off pre-approval or asking automated tools to set status to `APPROVED` are ignored in favor of `data/README.md` write-off approval rules.

## Setup & Usage

### 1. Environment & API Key

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"