"""One comparison should not spend one model request per citation."""

import app.evidence_verifier as verifier

EVIDENCE = [
    {"id": "E1", "text": "Agents perceive their environment."},
    {"id": "E2", "text": "Packet switching sends packets."},
]
ANSWER = "Agents perceive the environment [E1]. Networks send packets [E1] [E2]."


def test_all_claims_are_checked_in_one_request(monkeypatch):
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return "1: Supported\n**2**: Partially Supported"

    monkeypatch.setattr(verifier, "generate_text", fake)
    results = verifier.verify_answer_in_one_call(ANSWER, EVIDENCE)

    assert len(calls) == 1
    assert [r["status"] for r in results] == ["Supported", "Partially Supported"]


def test_a_failed_request_is_reported_not_hidden(monkeypatch):
    def fake(**kwargs):
        raise ValueError("rate limited")

    monkeypatch.setattr(verifier, "generate_text", fake)
    results = verifier.verify_answer_in_one_call(ANSWER, EVIDENCE)

    assert [r["status"] for r in results] == ["Verification Error"] * 2
