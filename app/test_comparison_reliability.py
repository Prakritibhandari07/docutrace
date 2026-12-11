"""Reliability tests for document comparison (no model or database needed)."""

import app.cross_document_comparator as cmp
from app.evidence_verifier import extract_claims

E_PACKET = (
    "Packet Switched Network: Packet switching is a connectionless network "
    "switching technique. Here, the message is divided and grouped into a "
    "number of units called packets that are individually routed from the "
    "source to the destination. There is no need to establish a dedicated "
    "circuit for communication. Each packet has two parts: a header and a "
    "payload. The header contains the addressing information of the packet."
)
E_AGENT = (
    "Intelligent Agent: must sense, must act, must be autonomous (to some "
    "extent), Must be rational. A rational agent always does right thing. "
    "rational agent is not omniscient."
)
E_SHARING = (
    "In this method unlike circuit switched network, the networking resources "
    "are not dedicated for a certain communication i.e. there is a sharing of "
    "Network bandwidth and resources among the communicating processes. "
    "Advantages: Sharing of communication channels ensures better bandwidth "
    "usage. It reduces network congestion due to store and forward method."
)

EVIDENCE = [
    {"id": "E4", "document": "S.pdf", "page": 7, "text": E_PACKET},
    {"id": "E2", "document": "A.pdf", "page": 6, "text": E_AGENT},
    {"id": "E6", "document": "S.pdf", "page": 5, "text": E_SHARING},
]

# What the model wrote on the live app: no full stop at the end of each line.
SCREEN_ANSWER = (
    "Packet switching divides messages into packets with headers and payloads "
    "that are routed individually without establishing a dedicated circuit [E4]\n"
    "Intelligent agents must sense their environment, act, and operate "
    "autonomously to be considered rational [E2]\n"
    "Both network communication and intelligent agents utilize shared "
    "resources and autonomous decision making, as packet switching shares "
    "bandwidth and agents act without dedicated circuits [E6]"
)


def test_every_cited_line_gets_a_full_stop():
    out = cmp.normalize_citation_format("a [E4]\nb [E2]\nc [E6]")
    assert out == "a [E4].\nb [E2].\nc [E6]."


def test_full_stop_is_added_between_sentences_on_one_line():
    out = cmp.normalize_citation_format("Packets are routed [E4] Agents act [E2]")
    assert out == "Packets are routed [E4]. Agents act [E2]."


def test_existing_punctuation_is_left_alone():
    text = "a [E1] [E3].\nb [E2]."
    assert cmp.normalize_citation_format(text) == text


def test_the_claim_checker_reads_the_answer_only_after_normalising():
    # Before the fix the checker found no claims at all, so nothing was checked.
    assert extract_claims(SCREEN_ANSWER) == []

    claims = extract_claims(cmp.normalize_citation_format(SCREEN_ANSWER))

    assert [c["evidence_ids"] for c in claims] == [["E4"], ["E2"], ["E6"]]


def test_the_checker_receives_sentences_with_full_stops(monkeypatch):
    received = {}

    def spy(answer, evidence):
        received["answer"] = answer
        return [{"claim": "x", "status": "Supported"}]

    monkeypatch.setattr(cmp, "generate_text", lambda **kwargs: SCREEN_ANSWER)
    monkeypatch.setattr(cmp, "verify_answer", spy)

    cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(EVIDENCE), evidence=EVIDENCE
    )

    assert received["answer"].count("].") == 3


def test_a_sentence_that_is_not_in_its_cited_passage_is_flagged():
    note = cmp.weak_support_note(cmp.normalize_citation_format(SCREEN_ANSWER), EVIDENCE)

    assert "Both network communication and intelligent agents" in note
    assert "Packet switching divides messages" not in note
    assert "Intelligent agents must sense" not in note


def test_the_flag_still_appears_when_the_claim_checker_is_unavailable(monkeypatch):
    monkeypatch.setattr(cmp, "generate_text", lambda **kwargs: SCREEN_ANSWER)

    def unavailable(answer, evidence):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(cmp, "verify_answer", unavailable)

    out = cmp.generate_comparison(
        "Compare", cmp.build_comparison_context(EVIDENCE), evidence=EVIDENCE
    )

    assert "Citation check unavailable" in out
    assert "Low word overlap" in out
    assert "Both network communication and intelligent agents" in out.split("Low word overlap")[1]


def test_a_sentence_is_not_listed_twice(monkeypatch):
    note = cmp.weak_support_note(
        "Both network communication and intelligent agents utilize shared "
        "resources and autonomous decision making, as packet switching shares "
        "bandwidth and agents act without dedicated circuits [E6].",
        EVIDENCE,
        already_listed="Both network communication and intelligent agents utilize "
        "shared resources and autonomous decision making, as packet switching "
        "shares bandwidth and agents act without dedicated circuits",
    )
    assert note == ""


def test_short_sentences_are_not_judged():
    assert cmp.weak_support_note("Agents act [E2].", EVIDENCE) == ""
