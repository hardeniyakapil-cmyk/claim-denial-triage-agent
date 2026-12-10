from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from triage_agent.agent import ClaimNotFoundError, ClaimTriageAgent
from triage_agent.config import get_settings
from triage_agent.schemas import TriageRequest, TriageResult


@lru_cache(maxsize=1)
def get_agent() -> ClaimTriageAgent:
    """Lazy singleton provider so tests can override without loading CSVs."""
    return ClaimTriageAgent()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Claim Denial Triage Agent API",
        version="0.1.0",
        description="Triages denied healthcare claim lines using payer policies and deterministic guardrails.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        settings = get_settings()
        return {
            "status": "ok",
            "as_of_date": settings.as_of_date.isoformat(),
            "provider": settings.llm_provider,
            "model": settings.llm_model,
        }

    @app.post("/triage", response_model=TriageResult)
    def triage_claim_line(
        payload: TriageRequest,
        agent: ClaimTriageAgent = Depends(get_agent),
    ) -> TriageResult:
        try:
            return agent.triage_line(payload.line_id)
        except ClaimNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to triage claim line '{payload.line_id}': {exc}",
            ) from exc

    return app


app = create_app()