"""Tests for the document-comparison fixes (no real model or database needed)."""

import app.cross_document_comparator as cmp


def make_evidence():
    return [
        {"id": "E1", "document": "A.pdf", "source": "A.pdf", "document_id": "A.pdf",
         "page": 1, "text": "Circuit switching needs a dedicated path.", "relevance": 0.40},
        {"id": "E2", "document": "B.pdf", "source": "B.pdf", "document_id": "B.pdf",
         "page": 2, "text": "Packet switching splits data into packets.", "relevance": 0.35},
    ]


def test_missing_document_is_reported_and_answer_is_still_shown(monkeypatch):
    only_a = [make_evidence()[0]]

    monkeypatch.setattr(
        cmp, "retrieve_comparison_evidence", lambda **kwargs: (only_a, {})
    )
    monkeypatch.setattr(
        cmp, "generate_text",
        lambda **kwargs: "A needs a dedicated path [E1].",
    )
    monkeypatch.setattr(
        cmp, "verify_answer",
        lambda answer, evidence: [
            {"claim": "A needs a dedicated path", "status": "Supported"}
        ],
    )

    answer, evidence = cmp.compare_documents("Compare them", ["A.pdf", "B.pdf"])

    assert "A needs a dedicated path [E1]." in answer
    assert "Evidence Limitations" in answer
    assert "B.pdf" in answer.split("Evidence Limitations")[1]
    assert evidence == only_a


def run_generate(monkeypatch, model_text, verification):
    monkeypatch.setattr(cmp, "generate_text", lambda **kwargs: model_text)
    monkeypatch.setattr(cmp, "verify_answer", lambda answer, evidence: verification)
    evidence = make_evidence()
    return cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(evidence), evidence=evidence
    )


def test_fully_supported_answer_has_no_warning(monkeypatch):
    text = "A needs a dedicated path [E1]. B splits data into packets [E2]."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
        {"claim": "B splits data into packets", "status": "Supported"},
    ])
    assert out == text


def test_answer_is_kept_when_claims_are_partially_supported(monkeypatch):
    text = "A needs a dedicated path [E1]. B splits data into packets [E2]."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
        {"claim": "B splits data into packets", "status": "Partially Supported"},
    ])
    assert text in out
    assert "Verification notes" in out
    assert "B splits data into packets" in out


def test_answer_is_kept_and_flagged_when_a_claim_is_unsupported(monkeypatch):
    text = "A needs a dedicated path [E1]. B is always faster [E2]."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
        {"claim": "B is always faster", "status": "Unsupported"},
    ])
    assert text in out
    assert "Not supported by the cited evidence" in out
    assert "B is always faster" in out


def test_answer_is_kept_when_verification_fails(monkeypatch):
    text = "A needs a dedicated path [E1]. B splits data into packets [E2]."
    monkeypatch.setattr(cmp, "generate_text", lambda **kwargs: text)

    def broken(answer, evidence):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(cmp, "verify_answer", broken)
    evidence = make_evidence()
    out = cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(evidence), evidence=evidence
    )
    assert text in out
    assert "Citation check unavailable" in out


def test_markdown_headings_do_not_fail_the_citation_check(monkeypatch):
    text = "## Comparison\nA needs a dedicated path [E1]. B splits data into packets [E2]."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
        {"claim": "B splits data into packets", "status": "Supported"},
    ])
    assert "missing or invalid" not in out
    assert "A needs a dedicated path [E1]." in out


def test_uncited_sentences_are_listed_and_the_answer_is_kept(monkeypatch):
    text = "A needs a dedicated path [E1]. B is simply better."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
    ])
    assert "A needs a dedicated path [E1]." in out
    assert "B is simply better." in out
    assert "Sentences without a citation" in out
    assert "- B is simply better." in out


def test_answer_with_no_citations_is_rejected(monkeypatch):
    out = run_generate(monkeypatch, "B is simply better. A is slower.", [])
    assert "missing or invalid" in out


def test_header_only_passages_are_skipped(monkeypatch):
    header = "DATA COMMUNICATION AND COMPUTER NETWORK BIM II SEMESTER Compiled By:Sudip"
    passages = [
        {"text": header, "source": "A.pdf", "page": 11, "relevance": 0.40, "distance": 1.0},
        {"text": header + " Packet switching splits a message into packets that are routed separately.",
         "source": "A.pdf", "page": 7, "relevance": 0.40, "distance": 1.0},
        {"text": header + " Circuit switching reserves a dedicated path for the whole call.",
         "source": "A.pdf", "page": 5, "relevance": 0.39, "distance": 1.0},
        {"text": header + " Switching nodes forward data towards the destination.",
         "source": "A.pdf", "page": 2, "relevance": 0.38, "distance": 1.0},
        # A page that has no header at all must not be affected.
        {"text": "There is no addressing involved in switching during data transfer here.",
         "source": "A.pdf", "page": 4, "relevance": 0.37, "distance": 1.0},
    ]
    monkeypatch.setattr(cmp, "retrieve_documents", lambda **kwargs: passages)

    evidence, counts = cmp.retrieve_comparison_evidence(
        "How does packet switching work?", ["A.pdf"]
    )

    pages = [item["page"] for item in evidence]
    assert 11 not in pages
    assert 7 in pages


def test_header_detection_works_when_some_passages_have_no_header():
    header = "DATA COMMUNICATION AND COMPUTER NETWORK BIM II SEMESTER Compiled By:Sudip"
    docs = [
        {"text": header + " first"},
        {"text": header},
        {"text": header + " third"},
        {"text": "There is no header on this page at all."},
    ]
    found = cmp.common_header_words(docs)
    assert found[:5] == ["DATA", "COMMUNICATION", "AND", "COMPUTER", "NETWORK"]
    assert cmp.common_header_words([{"text": "short one"}]) == []


def test_topic_rules_no_longer_hide_relevant_passages(monkeypatch):
    # The old code dropped passages for "advantage" questions unless they
    # contained special switching words. A relevant passage must now be kept.
    passage = {
        "text": "Compilers translate whole programs before running them.",
        "source": "A.pdf", "page": 3, "relevance": 0.40, "distance": 1.0,
    }
    monkeypatch.setattr(cmp, "retrieve_documents", lambda **kwargs: [passage])

    evidence, counts = cmp.retrieve_comparison_evidence(
        "What are the advantages of compilers?", ["A.pdf"]
    )

    assert len(evidence) == 1
    assert evidence[0]["page"] == 3


def test_citation_note_is_not_sent_to_claim_verification(monkeypatch):
    received = {}

    def spy(answer, evidence):
        received["answer"] = answer
        return [{"claim": "A needs a dedicated path", "status": "Supported"}]

    monkeypatch.setattr(
        cmp, "generate_text",
        lambda **kwargs: "A needs a dedicated path [E1]. B is simply better.",
    )
    monkeypatch.setattr(cmp, "verify_answer", spy)
    evidence = make_evidence()

    out = cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(evidence), evidence=evidence
    )

    assert "Sentences without a citation" not in received["answer"]
    assert "Sentences without a citation" in out
    assert "Not supported by the cited evidence" not in out


def test_header_does_not_grow_past_the_header_into_page_text():
    header = "DATA COMMUNICATION AND COMPUTER NETWORK BIM II SEMESTER Compiled By:Sudip Raj Khadka"
    docs = [
        {"text": header + " Packet Switched Network: Packet switching is connectionless."},
        {"text": header},  # a page that has only the header
        {"text": header + " \u2022 Circuit switching reserves a path."},
        {"text": header + " \u2022 In this method the sender adds the address."},
        {"text": header + " \u2022 An electrical path is established first."},
        {"text": "\u2022 There is no addressing involved during data transfer."},
    ]

    found = cmp.common_header_words(docs)

    assert " ".join(found) == header


def test_header_only_page_is_skipped_even_when_other_pages_share_a_bullet(monkeypatch):
    header = "DATA COMMUNICATION AND COMPUTER NETWORK BIM II SEMESTER Compiled By:Sudip Raj Khadka"
    passages = [
        {"text": header, "source": "A.pdf", "page": 11, "relevance": 0.40, "distance": 1.0},
        {"text": header + " \u2022 Packet switching splits a message into packets that are routed separately.",
         "source": "A.pdf", "page": 7, "relevance": 0.40, "distance": 1.0},
        {"text": header + " \u2022 Circuit switching reserves a dedicated path for the whole call.",
         "source": "A.pdf", "page": 5, "relevance": 0.39, "distance": 1.0},
        {"text": header + " \u2022 Switching nodes forward data towards the destination.",
         "source": "A.pdf", "page": 2, "relevance": 0.38, "distance": 1.0},
    ]
    monkeypatch.setattr(cmp, "retrieve_documents", lambda **kwargs: passages)

    evidence, counts = cmp.retrieve_comparison_evidence(
        "How does packet switching work?", ["A.pdf"]
    )

    assert 11 not in [item["page"] for item in evidence]
    assert 7 in [item["page"] for item in evidence]


def test_uncited_sentences_are_not_listed_twice(monkeypatch):
    text = "A needs a dedicated path [E1]. B is simply better."
    out = run_generate(monkeypatch, text, [
        {"claim": "A needs a dedicated path", "status": "Supported"},
        {"claim": "B is simply better", "status": "Unsupported"},
    ])
    assert "Not supported by the cited evidence" in out
    assert "Sentences without a citation" not in out
    assert out.count("B is simply better") == 2  # once in the answer, once in the warning


def test_citation_groups_are_written_in_one_standard_format():
    f = cmp.normalize_citation_format
    assert f("congestion ([E1], [E3]).") == "congestion [E1] [E3]."
    assert f("delays ([E2]).") == "delays [E2]."
    assert f("x [E1, E3].") == "x [E1] [E3]."
    assert f("x [E3][E2].") == "x [E3] [E2]."
    assert f("x [E1] and [E4].") == "x [E1] [E4]."
    assert f("(Packet switching [E1]) is fine.") == "(Packet switching [E1]) is fine."
    assert f("no citation here.") == "no citation here."


def test_parenthesised_citations_reach_the_checker_in_standard_format(monkeypatch):
    received = {}

    def spy(answer, evidence):
        received["answer"] = answer
        return [{"claim": "ok", "status": "Supported"}]

    monkeypatch.setattr(
        cmp, "generate_text",
        lambda **kwargs: "A needs a dedicated path ([E1]). B splits data into packets ([E2], [E1]).",
    )
    monkeypatch.setattr(cmp, "verify_answer", spy)
    evidence = make_evidence()

    out = cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(evidence), evidence=evidence
    )

    assert received["answer"] == (
        "A needs a dedicated path [E1]. B splits data into packets [E2] [E1]."
    )
    assert "(" not in out
