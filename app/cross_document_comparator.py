import re
import requests

from app.llm_client import generate_text
from app.evidence_verifier import verify_answer_in_one_call as verify_answer
from app.retriever import (
    retrieve_documents,
    extract_query_keywords,
    keyword_overlap,
)


# ============================================================
# CONFIGURATION
# ============================================================

# ============================================================
# RETRIEVE EVIDENCE FROM EACH DOCUMENT
# ============================================================





def common_header_words(documents, min_count=3, min_words=4, max_words=40):
    """Find a page header that starts several retrieved passages.

    Returns the header as a list of words, or an empty list if there is none.
    Not every passage has to start with it (some pages have no header).
    """
    # [fix] stable prefix
    word_lists = [
        str(item.get("text") or "").split()
        for item in documents
        if isinstance(item, dict)
    ]
    word_lists = [words for words in word_lists if words]

    best = []
    base_count = 0

    for length in range(min_words, max_words + 1):
        counts = {}
        for words in word_lists:
            if len(words) >= length:
                key = tuple(words[:length])
                counts[key] = counts.get(key, 0) + 1

        if not counts:
            break

        key, count = max(counts.items(), key=lambda pair: pair[1])

        if length == min_words:
            if count < min_count:
                break
            base_count = count
        elif count < base_count:
            # Passages that carry the header no longer agree: the header ends.
            break

        best = list(key)

    return best


def retrieve_comparison_evidence(
    query: str,
    document_ids: list,
    n_results: int = 6,
):
    """Retrieve and rank evidence separately for every selected document."""
    print(f"[Comparison Debug] document_ids received: {document_ids!r}")
    """Retrieve and rank evidence separately for every selected document."""
    if not document_ids:
        return [], {}

    evidence = []
    evidence_counts = {}
    query_keywords = extract_query_keywords(query)

    for document_id in document_ids:
        try:
            print(
                f"[Comparison Debug] Selected document ID: "
                f"{document_id!r}"
            )

            retrieved_documents = retrieve_documents(
                query=query,
                document_id=document_id,
                n_results=max(n_results, 12),
                apply_evidence_filter=False,
            ) or []

            print(
                f"[Comparison Debug] Requested document: {document_id!r}"
            )
            print(
                f"[Comparison Debug] Retrieved sources: "
                f"{[doc.get('source') for doc in retrieved_documents]}"
            )
            print(
                f"[Comparison Debug] Retrieved count: "
                f"{len(retrieved_documents)}"
            )



            header_words = common_header_words(retrieved_documents)
            candidates = []
            for doc in retrieved_documents:
                if not isinstance(doc, dict):
                    continue

                text = str(doc.get("text") or "").strip()
                if not text:
                    continue

                # [fix] majority header
                # Skip passages that contain only a repeated page header or footer.
                body_words = text.split()
                if header_words and body_words[:len(header_words)] == header_words:
                    body_words = body_words[len(header_words):]

                if len(" ".join(body_words)) < 40:
                    print(
                        f"[Comparison Debug] Skipped header-only passage: "
                        f"{document_id}, page {doc.get('page', 'Unknown')}"
                    )
                    continue


                text_lower = text.lower()
                query_lower = query.lower()


                overlap = keyword_overlap(query_keywords, text)
                relevance = float(doc.get("relevance") or 0)

                print(
                    f"[Comparison Debug] {document_id}: "
                    f"relevance={relevance}, "
                    f"keyword_overlap={overlap}"
                )

                if relevance >= 0.25 and overlap >= 1:
                    candidates.append(doc)
                    print(
                        f"[Comparison Debug] ACCEPTED: {document_id}, "
                        f"page {doc.get('page', 'Unknown')}"
                    )
                else:
                    print(
                        f"[Comparison Debug] REJECTED: {document_id}, "
                        f"page {doc.get('page', 'Unknown')}, "
                        f"relevance={relevance}, overlap={overlap}"
                    )


            # Rank each document's candidates by relevance.
            candidates.sort(
                key=lambda item: float(item.get("relevance") or 0),
                reverse=True,
            )

            # Retain up to three passages from each document.
            selected_documents = candidates[:3]
            document_count = 0

            for document in selected_documents:
                text = str(document.get("text") or "").strip()
                if not text:
                    continue

                evidence_id = f"E{len(evidence) + 1}"
                source = str(document.get("source") or document_id)

                evidence.append({
                    "id": evidence_id,
                    "document": source,
                    "source": source,
                    "document_id": str(document_id),
                    "page": document.get("page", "Unknown"),
                    "text": text,
                    "relevance": document.get("relevance"),
                    "distance": document.get("distance"),
                })

                document_count += 1

            evidence_counts[document_id] = {
                "count": document_count,
                "error": None,
            }

            print(
                f"[Comparison Debug] {document_id}: "
                f"{document_count} relevant chunks retained"
            )

        except Exception as exc:
            evidence_counts[document_id] = {
                "count": 0,
                "error": str(exc),
            }
            print(
                f"[Comparison Debug] {document_id}: ERROR: {exc}"
            )

    return evidence, evidence_counts

# ============================================================
# BUILD EVIDENCE CONTEXT
# ============================================================

def build_comparison_context(evidence):
    """Format evidence clearly for accurate citations."""

    context_parts = []

    for item in evidence:
        context_parts.append(
            f"""
[{item['id']}]

Document: {item['document']}
Page: {item['page']}

Evidence passage:
{item['text']}

Citation instruction:
Use [{item['id']}] only for claims directly
supported by this passage.
"""
        )

    return "\n\n".join(context_parts)

# ============================================================
# GENERATE AND VALIDATE COMPARISON
# ============================================================


def normalize_citation_format(text):
    """Write citations the way the claim checker expects them.

    - "([E1], [E3])", "[E1], [E3]" and "[E1, E3]" all become "[E1] [E3]".
    - A sentence that ends with its citation but has no full stop gets one.
    """
    def tidy(match):
        ids = list(dict.fromkeys(
            item.upper() for item in re.findall(r"E\d+", match.group(0), re.IGNORECASE)
        ))
        leading = match.group(1) if match.lastindex and match.group(1) else ""
        return leading + " ".join(f"[{item}]" for item in ids)

    group = r"\[E\d+\](?:[ \t]*(?:,|;|and|&)?[ \t]*\[E\d+\])*"

    # [E1, E3]  ->  [E1] [E3]
    text = re.sub(
        r"(\[)\s*E\d+(?:\s*[,;]\s*E\d+)+\s*\]",
        lambda m: " ".join(
            f"[{item.upper()}]" for item in re.findall(r"E\d+", m.group(0), re.IGNORECASE)
        ),
        text,
        flags=re.IGNORECASE,
    )

    # ([E1], [E3])  or  [E1], [E3]  or  [E1][E3]  ->  [E1] [E3]
    text = re.sub(
        r"([ \t]*)(?:\([ \t]*" + group + r"[ \t]*\)|" + group + r")",
        tidy,
        text,
        flags=re.IGNORECASE,
    )

    # No space between the last citation and the full stop.
    text = re.sub(r"(\[E\d+\])[ \t]+([.!?])", r"\1\2", text)

    # [fix] full stops
    # The claim checker only finds sentences that end in . ! or ?, so a
    # sentence that ends with its citation gets a full stop.
    text = re.sub(r"(\[E\d+\])[ \t]*(?=\n|$)", r"\1.", text, flags=re.MULTILINE)
    text = re.sub(r"(\[E\d+\])(?=[ \t]+[A-Z][a-z])", r"\1.", text)

    return text


def weak_support_note(answer, evidence, already_listed="", threshold=0.5, min_words=4):
    """List cited sentences whose wording barely appears in the cited passages.

    This needs no language model, so it still works when the claim checker is
    unavailable. It is a warning, not proof: a paraphrase can also score low.
    """
    passages = {
        str(item.get("id")): str(item.get("text") or "")
        for item in evidence
        if item.get("id")
    }
    filler = re.compile(
        r"\b(both|while|whereas|however|similarly|likewise|contrast|overall|"
        r"also|between|compare[sd]?|comparison|differences?|different|similar|"
        r"unlike|documents?)\b",
        re.IGNORECASE,
    )

    guarded = re.sub(r"(?i)\.(pdf|docx?|txt)\b", "<FILE_EXT>", answer)
    guarded = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", guarded)

    weak = []

    for line in guarded.splitlines():
        for part in re.split(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])", line):
            part = part.strip().replace("<FILE_EXT>", ".")
            ids = re.findall(r"\[(E\d+)\]", part)

            if not part or not ids:
                continue

            sentence = filler.sub(" ", re.sub(r"\[E\d+\]", "", part))
            keywords = extract_query_keywords(sentence)

            if len(keywords) < min_words:
                continue

            cited_text = " ".join(passages.get(i, "") for i in dict.fromkeys(ids))

            if keyword_overlap(keywords, cited_text) / len(keywords) >= threshold:
                continue

            plain = re.sub(r"\s*\[E\d+\]", "", part).strip()

            if plain.rstrip(".!? ") in already_listed:
                continue

            weak.append(plain)

    if not weak:
        return ""

    return (
        "\n\n> ⚠️ Low word overlap with the cited passages (please check the "
        "evidence):\n\n"
        + "\n".join(f"- {sentence}" for sentence in weak)
    )


def comparison_verification_notes(verification_results):
    """Turn claim-verification results into a visible warning note.

    Verification is advisory: the comparison is always shown, and any
    claim that could not be fully verified is listed below it.
    """
    if not verification_results:
        return (
            "\n\n> Citation check unavailable: the claims could not be "
            "checked automatically. Please read the cited evidence below."
        )

    unsupported = [
        item for item in verification_results
        if item.get("status") == "Unsupported"
    ]
    errors = [
        item for item in verification_results
        if item.get("status") == "Verification Error"
    ]
    partial = [
        item for item in verification_results
        if item.get("status") == "Partially Supported"
    ]

    notes = []

    if unsupported:
        notes.append(
            "**Not supported by the cited evidence:**\n"
            + "\n".join(f"- {item.get('claim', '').strip()}" for item in unsupported)
        )

    if partial:
        notes.append(
            "**Only partly supported (check the evidence):**\n"
            + "\n".join(f"- {item.get('claim', '').strip()}" for item in partial)
        )

    if errors:
        notes.append(
            f"**{len(errors)} claim(s) could not be checked automatically.** "
            "Please read the cited evidence."
        )

    if not notes:
        return ""

    return "\n\n> ⚠️ Verification notes\n\n" + "\n\n".join(notes)


def generate_comparison(query: str, context: str, evidence=None):
    """Generate an evidence-grounded answer and verify citation IDs."""
    evidence = evidence or []

    valid_ids = {
        str(item.get("id", "")).strip()
        for item in evidence
        if item.get("id")
    }

    if not valid_ids:
        return "Insufficient evidence: no citation sources are available."

    asks_two_sentences = bool(
        re.search(r"\btwo sentences\b|\b2 sentences\b", query, re.I)
    )
    asks_one_difference = bool(
        re.search(r"\bone difference\b|\bsingle difference\b", query, re.I)
    )

    if asks_two_sentences:
        format_rule = """
        Answer in exactly TWO sentences.
        Use clear, concise academic language.
        Put citations at the end of each sentence.
        """
        num_predict = 1000

    elif asks_one_difference:
        format_rule = """
        Explain exactly ONE difference.
        Write one sentence starting with 'The main difference is that',
        contrasting both subjects on the same point, such as what each one is.
        Use the word 'whereas', cite both sides, and end with a full stop.
        Do not add other facts or drop qualifiers such as 'to some extent'.
        """
        num_predict = 1000

    else:
        format_rule = """
        Write a real comparison, not a list of facts. At most 6 sentences.
        First state the main difference, citing evidence from each document.
        Then describe each side in two or three plain sentences.
        Mention a similarity only if the evidence clearly states it for both.
        Never repeat a point. Cite every sentence and end it with a full stop.
        """
        num_predict = 1500

    prompt = f"""
You are DocuTrace, a document comparison assistant.

Answer the user's question using ONLY the retrieved evidence.


MANDATORY CITATION RULES:

1. Every factual sentence MUST have a citation.
2. Citations must appear immediately at the end
   of the sentence.
3. Use only the supplied evidence IDs.
4. Each citation must directly support the
   specific statement it follows.
5. Do not cite a passage merely because it
   discusses the same general topic.
6. Do not combine unrelated facts into one
   sentence with a shared citation.
7. If two documents support different parts
   of a comparison, cite each part separately.
8. Never invent document names, page numbers,
   statistics, definitions, or explanations.
9. If evidence does not support a claim,
   omit that claim.
10. Do not cite evidence that contradicts
    the statement being made.
11. Never use a citation as decoration.

Example:
Packet switching divides a message into individually routed packets [E3].
Each packet contains a header and a payload [E3].

{format_rule}

USER QUESTION:
{query}

RETRIEVED EVIDENCE:
{context}

Return the answer with citations included in the text.
"""

    def call_ollama(current_prompt, limit):
        return generate_text(
            prompt=current_prompt,
            temperature=0.0,
            max_tokens=limit,
            timeout=180,
        )

    def extract_valid_citations(text):
        found = re.findall(r"\[(E\d+)\]", text)
        return [citation for citation in found if citation in valid_ids]

    
    def every_sentence_has_valid_citation(text, valid_ids):
        if not text or not text.strip():
            return False

        # Protect periods in filenames before splitting sentences.
        protected_text = re.sub(
            r"(?i)\.(pdf|docx?|txt)\b",
            "<FILE_EXT>",
            text.strip()
        )

        protected_text = re.sub(
            r"(?m)^\s*#{1,6}\s+.*$", "", protected_text
        )

        # [fix] headings ignored
        protected_text = re.sub(
            r"(?m)^\s*#{1,6}\s+.*$", "", protected_text
        )

        sentences = [
            sentence.strip().replace("<FILE_EXT>", ".")
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                protected_text
            )
            if sentence.strip()
        ]

        if not sentences:
            return False

        for sentence in sentences:
            citations = re.findall(
                r"\[(E\d+)\]",
                sentence,
                re.IGNORECASE
            )

            if not citations:
                return False

            if any(
                citation.upper() not in valid_ids
                for citation in citations
            ):
                return False

        return True


    try:
        result = call_ollama(prompt, num_predict)

        if not result:
            return (
                "The model could not generate an answer "
                "from the retrieved evidence."
            )

        # If the model ignored citations, retry with a stricter instruction.
        if not every_sentence_has_valid_citation(result, valid_ids):
            retry_prompt = f"""
Answer this question using only the evidence below:
{query}

Evidence:
{context}

Available citation IDs: {", ".join(f"[{item}]" for item in sorted(
    valid_ids, key=lambda value: int(value[1:])
))}

Write 2-4 concise factual sentences. Each factual sentence MUST end
with a citation copied exactly from the available IDs. Select citations
that directly support each sentence. Do not output uncited factual claims.
Output only the answer.
"""
            retry_result = call_ollama(retry_prompt, num_predict)

            if retry_result and every_sentence_has_valid_citation(retry_result, valid_ids):
                result = retry_result

        result = normalize_citation_format(result)

        # Remove malformed or unknown citations, retaining valid ones.
        def validate_citation(match):
            citation_id = match.group(1)
            return f"[{citation_id}]" if citation_id in valid_ids else ""

        result = re.sub(
            r"\[(E\d+)\]",
            validate_citation,
            result,
        )

        result = re.sub(r"\n{3,}", "\n\n", result).strip()

        # Do not silently present a completely uncited answer as verified.
        print("[Citation Debug] Answer:", repr(result), "Valid IDs:", sorted(valid_ids))
        removal_note = ""
        uncited_sentences = []
        if not every_sentence_has_valid_citation(result, valid_ids):
            guarded = re.sub(r"(?i)\.(pdf|docx?|txt)\b", "<FILE_EXT>", result)
            guarded = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", guarded)
            all_sentences = [
                part.strip().replace("<FILE_EXT>", ".")
                for part in re.split(r"(?<=[.!?])\s+", guarded)
                if part.strip()
            ]
            uncited_sentences = [
                part for part in all_sentences
                if not re.search(r"\[(E\d+)\]", part)
            ]

            if not all_sentences or len(uncited_sentences) == len(all_sentences):
                return (
                    "The model generated an answer with missing or invalid "
                    "sentence-level citations. Please retry the question; "
                    "the retrieved evidence is still available below."
                )

            # Keep the answer, but list what is not backed by a citation.
            removal_note = (
                "\n\n> ⚠️ Sentences without a citation (not backed by the evidence):\n\n"
                + "\n".join(f"- {part}" for part in uncited_sentences)
            )

        # Verification is advisory: always show the answer and attach notes
        # for claims that are unsupported, partial, or could not be checked.
        try:
            verification_results = verify_answer(result, evidence)
        except Exception as exc:
            print("[Verification Debug] Error:", exc)
            verification_results = []

        print("[Verification Debug] Results:", verification_results)

        notes_text = comparison_verification_notes(verification_results)

        # Do not list the same sentences twice.
        if removal_note and all(
            part.rstrip(".!? ") in notes_text for part in uncited_sentences
        ):
            removal_note = ""

        weak_note = weak_support_note(
            result, evidence, notes_text + removal_note
        )

        return result + notes_text + weak_note + removal_note

    except requests.exceptions.RequestException as exc:
        return (
            "Comparison generation failed. Check whether Ollama is running "
            "and the configured LLM provider is available. "
            f"Details: {exc}"
        )
    except (ValueError, TypeError) as exc:
        return f"Could not process the comparison response: {exc}"


def detect_contradictions(query: str, evidence: list):
    """Identify evidence-backed contradictions across documents."""
    if len(evidence) < 2:
        return ""

    cross_document_evidence = [
        item for item in evidence
        if item.get("id")
        and item.get("text")
        and item.get("document_id")
    ]

    if len({
        item["document_id"] for item in cross_document_evidence
    }) < 2:
        return ""

    def extract_claim_years(text):
        publication_patterns = (
            r"\bpublished\s+(?:in|on)\s+",
            r"\breport\s+(?:was\s+)?published\s+(?:in|on)\s+",
        )

        for pattern in publication_patterns:
            text = re.sub(
                pattern + r"(?:19|20)\d{2}\b",
                "",
                text,
                flags=re.I,
            )

        return set(
            re.findall(r"\b(?:19|20)\d{2}\b", text)
        )

    context = build_comparison_context(cross_document_evidence)

    valid_ids = {
        item["id"] for item in cross_document_evidence
    }

    prompt = f"""
You are DocuTrace's contradiction detection assistant.

Question:
{query}

Evidence:
{context}

Identify only genuine factual contradictions between different documents.
A contradiction means two sources make incompatible claims about the
same subject, attribute, timeframe, and conditions.

Before reporting a contradiction:
- Check whether both claims refer to the same reporting period.
- Check whether they describe the same conditions or circumstances.
- Different values from different years are not contradictions
  unless both sources explicitly refer to the same period.
- If the timeframe or conditions differ, do not report a contradiction.

Rules:
- Do not confuse different perspectives or complementary facts with
  contradictions.
- Do not invent facts.
- Every finding must cite evidence from BOTH documents.
- Put each finding in a separate paragraph.
- Each paragraph must independently cite valid evidence from
  at least two different documents.
- Use only the supplied evidence IDs.
- Include document names and page numbers.
- If no clear contradiction exists, state:
  No clear contradictions were identified.
- Return concise Markdown only.

"""

    try:
        result = generate_text(
            prompt=prompt,
            temperature=0.0,
            max_tokens=500,
            timeout=180,
        )
        if not result:
            return ""

        cited_ids = set(re.findall(r"\[(E\d+)\]", result))

        # Require valid citations from at least two documents.
        cited_evidence = [
            item for item in cross_document_evidence
            if item["id"] in cited_ids
        ]

        cited_documents = {
            item["document_id"] for item in cited_evidence
        }

        # A no-contradictions result does not require citations.
        if re.fullmatch(
            r"\s*no clear contradictions were identified\.?\s*",
            result,
            re.I,
        ):
            return result
        # Every individual finding must cite at least two documents.
        if not cited_ids or not cited_ids.issubset(valid_ids):
            return ""

        finding_blocks = re.split(
            r"\n\s*(?=(?:\d+[.)]|[-*])\s+)",
            result.strip(),
        )

        finding_blocks = [
            block.strip()
            for block in finding_blocks
            if block.strip()
        ]

        for block in finding_blocks:
            block_ids = set(
                re.findall(r"\[(E\d+)\]", block)
            )

            cited_items = [
                item for item in cross_document_evidence
                if item["id"] in block_ids
            ]
            claim_years = [
                extract_claim_years(item["text"])
                for item in cited_items
            ]

            explicit_years = [
                years for years in claim_years if years
            ]

            if len(explicit_years) >= 2:
                shared_years = set.intersection(*explicit_years)

                if not shared_years:
                    return ""


        # Ignore standalone Markdown headings.
            block = re.sub(
                r"(?m)^\s*#{1,6}\s+.*$",
                "",
                block,
            ).strip()

            if not block:
                continue

            sentences = [
                sentence.strip()
                for sentence in re.split(
                    r"(?<=[.!?])\s+",
                    block,
                )
                if sentence.strip()
            ]

            for sentence in sentences:
                sentence_ids = set(
                    re.findall(r"\[(E\d+)\]", sentence)
                )

                if (
                    not sentence_ids
                    or not sentence_ids.issubset(valid_ids)
                ):
                    return ""

            block_ids = set(re.findall(r"\[(E\d+)\]", block))

            block_documents = {
                item["document_id"]
                for item in cross_document_evidence
                if item["id"] in block_ids
            }

            if len(block_documents) < 2:
                return ""

        return result
    except (
        requests.exceptions.RequestException,
        ValueError,
        TypeError,
    ):
        return ""



# ============================================================
# MAIN COMPARISON FUNCTION
# ============================================================

def compare_documents(query: str, document_ids: list, n_results: int = 6):
    """Compare documents using relevant, document-specific evidence."""
    if not query or not query.strip():
        return "Please enter a comparison question.", []

    if not document_ids or len(document_ids) < 2:
        return "Please select at least two documents to compare.", []

    document_ids = list(dict.fromkeys(
        str(document_id).strip()
        for document_id in document_ids
        if document_id and str(document_id).strip()
    ))

    if len(document_ids) < 2:
        return "Please select at least two different documents to compare.", []

    evidence, evidence_counts = retrieve_comparison_evidence(
        query=query.strip(),
        document_ids=document_ids,
        n_results=n_results,
    )

    if not evidence:
        return "Insufficient evidence: no usable passages were retrieved.", []

    # Keep evidence balanced across documents and limit prompt size.
    balanced_evidence = []
    for document_id in document_ids:
        print(f"[Comparison Debug] Processing document: {document_id!r}")
        document_evidence = [
            item for item in evidence
            if item.get("document_id") == document_id
        ]
        balanced_evidence.extend(document_evidence[:3])


    evidence = balanced_evidence

    # Identify documents that have no retrieved evidence.
    missing_documents = [
        document_id
        for document_id in document_ids
        if not any(
            str(item.get("document_id", "")).strip() == str(document_id).strip()
            for item in evidence
        )
    ]

    # Build context and generate the answer from this exact evidence list.
    context = build_comparison_context(evidence)

    comparison = generate_comparison(
        query.strip(),
        context,
        evidence=evidence,
    )


    # Detect contradictions across the selected documents.
    contradictions = detect_contradictions(
        query.strip(),
        evidence,
    )

    if contradictions:
        comparison += (
            "\n\n### Potential Contradictions\n"
            + contradictions
        )


    # Report documents without evidence.
    if missing_documents:
        comparison += (
            "\n\n### Evidence Limitations\n"
            "No relevant evidence was retrieved from: "
            + ", ".join(missing_documents)
            + ". Claims about those documents cannot be verified."
        )

    return comparison, evidence
