import requests
import re

from app.llm_client import generate_text

DANGLING_WORDS = {
    "and", "or", "but", "because", "which", "where", "that",
    "with", "from", "to", "in", "of", "the", "a", "an",
}


def clean_answer(answer):
    """
    Remove an incomplete final line caused by the model stopping
    in the middle of generation.

    A line is treated as incomplete only when it does not end with
    sentence punctuation or a citation such as [E1], and either ends
    on a dangling word (e.g. "and", "of") or is a very short bullet.
    """

    answer = answer.strip()

    if not answer:
        return answer

    lines = [line.strip() for line in answer.splitlines() if line.strip()]

    if not lines:
        return answer

    last = lines[-1]

    ends_cleanly = bool(re.search(r"[.!?\]\)]$", last))

    if not ends_cleanly:
        last_word = re.sub(r"[^a-z]", "", last.split()[-1].lower())

        if last_word in DANGLING_WORDS:
            lines.pop()
        elif last.startswith("-") and len(last.split()) <= 5:
            lines.pop()

    return "\n".join(lines).strip()


def generate_answer(query, context):
    """
    Generate an evidence-backed answer using the configured LLM provider.
    """
    prompt = f"""


You are DocuTrace, an evidence-based document question answering system.

Answer the user's question using ONLY the supplied evidence.

IMPORTANT RULES:

1. Every factual statement MUST have a citation.
2. Use the exact citation IDs provided in the evidence, such as [E1], [E2], [E3].
3. NEVER invent citation IDs.
4. Do not use citations that are not present in the evidence.
5. Answer exactly what the user asks. If the user asks for two items,
   provide two items, not three or more. Do not add unrelated facts.
6. Identify the specific topic and requested information in the question
   before choosing facts from the evidence.

7. For questions asking for advantages, disadvantages, causes, features,
   or types, select facts that directly match that category.

8. When the question asks for a specific number of items, return that
   number of distinct items. Do not substitute other valid facts from
   the same passage.

9. Evaluate each evidence passage independently before using it.

10. Every factual sentence must be supported by at least one
    directly relevant evidence passage.

11. Cite only the evidence IDs that directly support that
    particular sentence.

12. Never cite a passage simply because it discusses the
    same general topic.

13. Do not include unrelated evidence IDs.

14. Put citations immediately after each complete sentence.

15. Never append a list of all retrieved evidence IDs
    to the end of the answer.

16. If one passage supports the sentence, use only that
    passage's citation.

17. Avoid repeating the same fact.

18. Each bullet must be a complete sentence.
19. Do not stop a sentence halfway.
20. Do not add information from your general knowledge.
21. If the evidence does not contain enough information, say:
   "The provided documents do not contain enough evidence to answer this question."
22. Do not write anything after the final complete bullet.
23. Do NOT write a heading such as "Answer:".

24. Preserve the document's meaning and wording as closely as possible.
25. Do not add explanations, mechanisms, or details that are not explicitly supported by the provided evidence.
26. If the evidence is incomplete, state only the part that it supports.
27. If the evidence explicitly states the same benefit or assertion as the claim,
    mark it Supported, even if the evidence does not explain why the benefit occurs.
28. Do not contradict a statement in the evidence by claiming that the same
    statement is not explicitly supported.
29. Distinguish between whether a benefit is stated in the document and whether
    the document explains the mechanism behind that benefit.
30. Every sentence must have its own citation immediately after it.
    Never attach an evidence ID that does not directly support that sentence.   

CITATION EXAMPLE:

Evidence:
[E1] A performance measure is a subjective measure used to
characterize how successful an agent is. It can be measured
in terms of speed, accuracy or quality of solutions,
power consumption, cost, etc.

[E4] A list of introductory topics including intelligent agents
and agent behaviour.

Question:
What is an agent's performance measure?

Correct answer:
An agent's performance measure is a subjective measure used
to characterize how successful an agent is. [E1]

It can be measured in terms of speed, accuracy or quality
of solutions, power consumption, cost, etc. [E1]

Both sentences must have their own citation.
Do not leave the first sentence uncited merely because
the second sentence uses the same evidence passage.

Incorrect answer:
An agent's performance measure is a subjective measure used to
characterize how successful an agent is. [E1] [E4]

Do not cite E4 because it does not establish the definition.

EVIDENCE:
{context}

USER QUESTION:
{query}

Write the answer now.
"""

    try:
        raw_answer = generate_text(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1500,
            timeout=180,
        )

        answer = clean_answer(raw_answer)

        if not answer:
            return (
                "The provided documents do not contain enough evidence "
                "to answer this question."
            )

        return answer

    except requests.exceptions.Timeout:
        return "The model took too long to respond. Please try again."

    
    
    except requests.exceptions.ConnectionError as error:
        return f"Could not connect to Ollama: {error}"



    except requests.exceptions.RequestException as error:
        status = getattr(getattr(error, "response", None), "status_code", None)

        if status == 429:
            return (
                "The language model service is rate-limited right now. "
                "Free OpenRouter models have usage limits, so please wait "
                "a moment and try again."
            )

        if status in (401, 403):
            return (
                "The language model service rejected the request. "
                "Check that OPENROUTER_API_KEY is set correctly in the "
                "app's secrets."
            )

        return f"An error occurred while contacting Ollama: {error}"
    
    except ValueError as error:
        error_message = str(error).lower()

        if (
            "empty response" in error_message
            or "empty message content" in error_message
        ):
            return (
                "The provided documents do not contain enough "
                "evidence to answer this question."
            )

        return f"An unexpected error occurred: {error}"

    except Exception as error:
        return f"An unexpected error occurred: {error}"    
