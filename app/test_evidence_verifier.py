from app import evidence_verifier


def test_supported_claims_are_verified(monkeypatch):
    answer = """
    Packet switching is a connectionless network switching technique. [E1]

    Each packet contains a header and a payload. [E1]

    The header contains addressing information. [E1]
    """

    evidence = [
        {
            "id": "E1",
            "document": "sWITCHING.pdf",
            "page": 7,
            "text": (
                "Packet switching is a connectionless network switching "
                "technique. The message is divided into packets. "
                "Each packet has two parts: a header and a payload. "
                "The header contains the addressing information."
            ),
        }
    ]

    monkeypatch.setattr(
        evidence_verifier,
        "llm_verify_claim",
        lambda claim, evidence_items: {
            "status": "Supported",
            "reason": "Mocked LLM response for offline testing.",
        },
    )

    results = evidence_verifier.verify_answer(answer, evidence)

    assert len(results) == 3
    assert all(result["status"] == "Supported" for result in results)
    assert all("E1" in result["evidence_ids"] for result in results)


def test_verify_claim_preserves_llm_reason(monkeypatch):
    evidence = [
        {
            "id": "E1",
            "document": "sWITCHING.pdf",
            "page": 8,
            "text": (
                "It allows simultaneous usage of the same "
                "channel by multiple users."
            ),
        }
    ]

    expected_reason = (
        "The evidence establishes simultaneous channel sharing, "
        "but does not independently identify the subject."
    )

    monkeypatch.setattr(
        evidence_verifier,
        "llm_verify_claim",
        lambda claim, evidence_items: {
            "status": "Partially Supported",
            "reason": expected_reason,
        },
    )

    result = evidence_verifier.verify_claim(
        "Packet switching allows simultaneous usage of the same "
        "channel by multiple users.",
        ["E1"],
        evidence,
    )

    assert result["status"] == "Partially Supported"
    assert result["reason"] == expected_reason


def test_explicit_channel_sharing_evidence_is_partially_supported(monkeypatch):
    evidence = [
        {
            "id": "E2",
            "document": "sWITCHING.pdf",
            "page": 8,
            "text": (
                "It allows simultaneous usage of the same channel "
                "by multiple users. It ensures better bandwidth usage."
            ),
        }
    ]

    monkeypatch.setattr(
        evidence_verifier,
        "llm_verify_claim",
        lambda claim, evidence_items: {
            "status": "Partially Supported",
            "reason": (
                "The evidence establishes simultaneous usage "
                "of the same channel by multiple users, "
                "but does not independently identify the subject."
            ),
        },
    )

    result = evidence_verifier.verify_claim(
        "Packet switching allows simultaneous usage of the same "
        "channel by multiple users.",
        ["E2"],
        evidence,
    )

    assert result["status"] == "Partially Supported"
    assert "simultaneous usage" in result["reason"].lower()


def test_ollama_connection_failure_returns_verification_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    def raise_connection_error(*args, **kwargs):
        raise evidence_verifier.requests.exceptions.ConnectionError(
            "Ollama is unavailable"
        )

    monkeypatch.setattr(
        evidence_verifier.requests,
        "post",
        raise_connection_error,
    )

    evidence = [
        {
            "id": "E3",
            "document": "networking.pdf",
            "page": 5,
            "text": "The network uses several switching techniques.",
        }
    ]

    result = evidence_verifier.verify_claim(
        "Packet switching allows simultaneous channel sharing.",
        ["E3"],
        evidence,
    )

    assert result["status"] == "Verification Error"
    assert "Ollama is unavailable" in result["reason"]

def test_uncited_sentence_does_not_inherit_paragraph_citation():
    answer = (
        "Packet switching divides messages into packets. [E1] "
        "It always guarantees zero network congestion."
    )

    results = evidence_verifier.extract_claims(answer)

    assert len(results) == 2

    assert results[0]["evidence_ids"] == ["E1"]
    assert results[1]["evidence_ids"] == []

def test_mixed_citation_statuses_are_partially_supported(monkeypatch):
    evidence = [
        {"id": "E1", "text": "Evidence supporting the claim."},
        {"id": "E2", "text": "Evidence unrelated to the claim."},
    ]

    def mock_verify(claim, evidence_items):
        evidence_id = evidence_items[0]["id"]

        if evidence_id == "E1":
            return {
                "status": "Supported",
                "reason": "E1 supports the claim.",
            }

        return {
            "status": "Unsupported",
            "reason": "E2 does not support the claim.",
        }

    monkeypatch.setattr(
        evidence_verifier,
        "llm_verify_claim",
        mock_verify,
    )

    result = evidence_verifier.verify_claim(
        "The claim being checked.",
        ["E1", "E2"],
        evidence,
    )

    assert result["status"] == "Partially Supported"
    assert result["evidence_ids"] == ["E1"]
    assert result["citation_results"][0]["status"] == "Supported"
    assert result["citation_results"][1]["status"] == "Unsupported"