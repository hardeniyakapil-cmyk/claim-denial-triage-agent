from fastapi.testclient import TestClient

from triage_agent.agent import ClaimNotFoundError
from triage_agent.api import create_app, get_agent
from triage_agent.schemas import TriageResult


class StubTriageAgent:
    """Offline fake agent for fast, deterministic API contract tests."""

    def triage_line(self, line_id: str) -> TriageResult:
        if line_id == "DL-0142":
            return TriageResult(
                line_id="DL-0142",
                action="APPEAL",
                deadline="2027-01-20",
                status="READY",
                reason="Submit first-level retro-authorization appeal with HIM clinical records.",
                citations=[
                    "kb/carc_rarc_reference.md#carc-197",
                    "kb/payer_policies/bluebonnet_health_plan_v1.md",
                ],
            )
        raise ClaimNotFoundError(f"Claim line '{line_id}' not found in denials.csv")


def _make_client() -> TestClient:
    app = create_app()
    app.dependency_overrides[get_agent] = lambda: StubTriageAgent()
    return TestClient(app)


def test_health_endpoint() -> None:
    client = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["as_of_date"] == "2026-10-30"


def test_triage_endpoint_success() -> None:
    client = _make_client()
    resp = client.post("/triage", json={"line_id": "DL-0142"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["line_id"] == "DL-0142"
    assert data["action"] == "APPEAL"
    assert data["deadline"] == "2027-01-20"
    assert data["status"] == "READY"
    assert len(data["citations"]) == 2


def test_triage_endpoint_not_found() -> None:
    client = _make_client()
    resp = client.post("/triage", json={"line_id": "DL-9999"})
    assert resp.status_code == 404


def test_triage_endpoint_validation_error() -> None:
    client = _make_client()
    resp = client.post("/triage", json={"line_id": ""})
    assert resp.status_code == 422