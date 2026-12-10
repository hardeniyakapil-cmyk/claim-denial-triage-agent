from pathlib import Path

from triage_agent.data_loader import DenialRepository, parse_currency


def test_parse_currency_formats() -> None:
    assert parse_currency("$1,250.00") == 1250.0
    assert parse_currency("-$45.50") == -45.5
    assert parse_currency("$-45.50") == -45.5
    assert parse_currency("($120.00)") == -120.0
    assert parse_currency("$500.00") == 500.0


def test_repository_loads_payers_aliases_and_open_claims(tmp_path: Path) -> None:
    (tmp_path / "payers.csv").write_text(
        "payer_id,payer_name,aliases,appeal_window_days,window_type,timely_filing_days\n"
        "PYR-101,Bluebonnet Health Plan,Bluebonnet|BBHP,180,calendar,180\n",
        encoding="utf-8",
    )
    (tmp_path / "denials.csv").write_text(
        "line_id,claim_id,line_no,patient_id,payer_name,dos,cpt,modifiers,icd10,"
        "billed_amount,carc,rarc,denial_date,status,prior_resolution,note\n"
        'DL-0001,CLM-1,1,PAT-1,BBHP,2026-08-01,99213,25;59,M54.5,"$1,200.00",50,,2026-09-01,OPEN,,Check notes\n'
        'DL-0002,CLM-1,2,PAT-1,Bluebonnet,2026-08-01,99214,,M54.5,"-$50.00",45,,2026-09-01,CLOSED,NO_ACTION,\n',
        encoding="utf-8",
    )

    repo = DenialRepository(tmp_path)

    # Alias lookup is case-insensitive
    payer = repo.resolve_payer("bbhp")
    assert payer is not None
    assert payer.payer_id == "PYR-101"

    # Open filter returns only OPEN rows
    open_claims = repo.get_open_claims()
    assert len(open_claims) == 1
    assert open_claims[0].line_id == "DL-0001"
    assert open_claims[0].modifiers == ["25", "59"]
    assert open_claims[0].billed_amount == 1200.0

    # Closed row still accessible by ID and parses negative currency
    closed = repo.get_claim("DL-0002")
    assert closed is not None
    assert closed.billed_amount == -50.0