from app import cross_document_comparator


def test_compare_documents_returns_comparison_and_evidence(monkeypatch):
    expected_comparison = (
        "The OSI model has seven layers, while TCP/IP has four layers."
    )

    expected_evidence = [
        {
            "id": "E1",
            "document_id": "OSI and TCPIP.pdf",
            "document": "OSI and TCPIP.pdf",
            "page": 2,
            "text": "The OSI model consists of seven layers.",
        },
        {
            "id": "E2",
            "document_id": "OSI and TCPIP.pdf",
            "document": "OSI and TCPIP.pdf",
            "page": 3,
            "text": "The TCP/IP model consists of four layers.",
        },
    ]

    def mock_retrieve_comparison_evidence(
        query, document_ids, n_results
    ):
        return expected_evidence, {
            "OSI and TCPIP.pdf": 2,
            "sWITCHING.pdf": 0,
        }

    def mock_generate_comparison(query, context, evidence=None):
        return expected_comparison

    monkeypatch.setattr(
        cross_document_comparator,
        "retrieve_comparison_evidence",
        mock_retrieve_comparison_evidence,
    )
    monkeypatch.setattr(
        cross_document_comparator,
        "generate_comparison",
        mock_generate_comparison,
    )

    comparison, evidence = cross_document_comparator.compare_documents(
        "Compare the OSI model and TCP/IP model",
        ["OSI and TCPIP.pdf", "sWITCHING.pdf"],
    )

    assert expected_comparison in comparison
    assert "Evidence Limitations" in comparison
    assert "sWITCHING.pdf" in comparison
    assert evidence == expected_evidence
    assert len(evidence) == 2
    assert {item["id"] for item in evidence} == {"E1", "E2"}


def test_detect_contradictions_accepts_conflicting_claims_from_two_documents(
    monkeypatch,
):
    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The OSI model consists of seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The OSI model consists of five layers.",
        },
    ]

    monkeypatch.setattr(
        cross_document_comparator,
        "generate_text",
        lambda **kwargs: (
            "The layer count differs: Document A reports "
            "seven layers [E1], while Document B reports "
            "five layers [E2]."
        ),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI layer counts",
        evidence,
    )

    assert "seven layers" in result
    assert "five layers" in result
    assert "[E1]" in result
    assert "[E2]" in result


def test_detect_contradictions_rejects_single_document_evidence():
    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "text": "The OSI model consists of seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document A.pdf",
            "text": "The OSI model has seven layers.",
        },
    ]

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI layer counts",
        evidence,
    )

    assert result == ""


def test_detect_contradictions_rejects_claims_from_different_years(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The population was 1 million in 2020.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The population was 1.2 million in 2024.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The population figures conflict: "
                    "1 million [E1] versus 1.2 million [E2]."
                )
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare population figures",
        evidence,
    )

    assert result == ""


def test_detect_contradictions_rejects_invalid_citations(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The OSI model consists of seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The OSI model consists of five layers.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "The documents conflict [E1] [E99]."
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI layer counts",
        evidence,
    )

    assert result == ""


def test_detect_contradictions_rejects_complementary_facts(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The OSI model consists of seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The TCP/IP model consists of four layers.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "No clear contradictions were identified."
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI and TCP/IP models",
        evidence,
    )

    assert result == "No clear contradictions were identified."


def test_generate_comparison_retries_when_one_sentence_is_uncited(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {"id": "E1", "text": "The OSI model has seven layers."},
        {"id": "E2", "text": "TCP/IP has four layers."},
    ]
    monkeypatch.setattr(
        cross_document_comparator,
        "verify_answer",
        lambda answer, evidence: [
            {
                "claim": "The OSI model has seven layers.",
                "status": "Supported",
                "reason": "Mocked verification.",
                "evidence_ids": ["E1"],
                "partial_evidence_ids": [],
                "citation_results": [],
            },
            {
                "claim": "TCP/IP has four layers.",
                "status": "Supported",
                "reason": "Mocked verification.",
                "evidence_ids": ["E2"],
                "partial_evidence_ids": [],
                "citation_results": [],
            },
        ],
    )

    responses = iter([
        "The OSI model has seven layers [E1]. TCP/IP has four layers.",
        "The OSI model has seven layers [E1]. TCP/IP has four layers [E2].",
    ])

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: type(
            "Response",
            (),
            {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"response": next(responses)},
            },
        )(),
    )

    result = cross_document_comparator.generate_comparison(
        "Compare OSI and TCP/IP",
        "Evidence context",
        evidence,
    )

    assert "[E1]" in result
    assert "[E2]" in result
    assert "TCP/IP has four layers [E2]" in result


def test_generate_comparison_rejects_uncited_sentence_after_retry(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    responses = iter([
        "The OSI model has seven layers [E1]. Unsupported claim.",
        "The OSI model has seven layers [E1]. Still unsupported.",
    ])

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: type(
            "Response",
            (),
            {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"response": next(responses)},
            },
        )(),
    )

    result = cross_document_comparator.generate_comparison(
        "Compare the models",
        "Evidence context",
        [{"id": "E1", "text": "The OSI model has seven layers."}],
    )

    # Updated: the answer is kept, and the sentence without a citation is
    # flagged by claim verification or by the uncited-sentence note.
    assert "The OSI model has seven layers [E1]." in result
    assert "Unsupported claim." in result
    assert (
        "Sentences without a citation" in result
        or "Not supported by the cited evidence" in result
    )


def test_detect_contradictions_rejects_numbered_unsupported_findings(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The OSI model has seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The OSI model has five layers.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "1. Document A reports seven layers [E1].\n"
                    "2. Document B reports five layers [E2]."
                )
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI layer counts",
        evidence,
    )

    assert result == ""


def test_detect_contradictions_rejects_uncited_sentence(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The OSI model has seven layers.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The OSI model has five layers.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "Document A reports seven layers [E1], "
                    "while Document B reports five layers [E2]. "
                    "The TCP/IP model has six layers."
                )
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare OSI layer counts",
        evidence,
    )

    assert result == ""


def test_detect_contradictions_accepts_conflict_about_same_period(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": "The population in 2020 was 1 million.",
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": "The population in 2020 was 1.2 million.",
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The reported 2020 population differs: "
                    "1 million [E1] versus 1.2 million [E2]."
                )
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare 2020 population figures",
        evidence,
    )

    assert result
    assert "[E1]" in result
    assert "[E2]" in result


def test_detect_contradictions_accepts_same_census_period_with_different_publication_years(
    monkeypatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    evidence = [
        {
            "id": "E1",
            "document_id": "Document A.pdf",
            "document": "Document A.pdf",
            "page": 2,
            "text": (
                "The 2020 census counted 1 million residents. "
                "This report was published in 2021."
            ),
        },
        {
            "id": "E2",
            "document_id": "Document B.pdf",
            "document": "Document B.pdf",
            "page": 4,
            "text": (
                "The 2020 census counted 1.2 million residents. "
                "This report was published in 2022."
            ),
        },
    ]

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    "The 2020 census population figures conflict: "
                    "1 million [E1] versus 1.2 million [E2]."
                )
            }

    monkeypatch.setattr(
        cross_document_comparator.requests,
        "post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = cross_document_comparator.detect_contradictions(
        "Compare 2020 census population figures",
        evidence,
    )

    assert result
    assert "[E1]" in result
    assert "[E2]" in result