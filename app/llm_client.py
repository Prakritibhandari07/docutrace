import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

def get_config(name, default=None):
    value = os.getenv(name)

    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

OLLAMA_URL = "http://localhost:11434/api/generate"

# Room for models that think before they answer (see generate_text).
MIN_OPENROUTER_TOKENS = 2000
RETRY_OPENROUTER_TOKENS = 6000
OLLAMA_MODEL = "qwen2.5:3b"


def generate_text(
    prompt,
    temperature=0,
    max_tokens=500,
    timeout=180,
    model=None,
    use_verifier_model=False,
):
    """
    Generate text using local Ollama or hosted OpenRouter.
    Reject empty or malformed model responses.
    """

    provider = get_config("LLM_PROVIDER", "openrouter").lower()

    if provider == "ollama":
        payload = {
            "model": model or OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()

        data = response.json()
        output = str(data.get("response") or "").strip()

        if not output:
            raise ValueError(
                f"Ollama returned an empty response. "
                f"Response fields: {list(data.keys())}"
            )

        return output

    if provider == "openrouter":
        api_key = get_config("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not configured.")

        model_name = (
            get_config(
                "OPENROUTER_VERIFIER_MODEL",
                get_config("OPENROUTER_MODEL", "openrouter/free"),
            )
            if use_verifier_model
            else model or get_config("OPENROUTER_MODEL", "openrouter/free")
        )

        # Many free models "think" before they answer, and that hidden
        # thinking counts against max_tokens. A small limit can be used up
        # completely, leaving no room for the answer. So allow more room, and
        # retry once with a much bigger limit if the answer still comes back empty.
        budget = max(max_tokens, MIN_OPENROUTER_TOKENS)
        finish_reason = None
        retried_for_length = False

        # Ask thinking models to think briefly. Set OPENROUTER_REASONING_EFFORT
        # to "off" to leave the model's own default.
        effort = str(get_config("OPENROUTER_REASONING_EFFORT", "low") or "")
        effort = effort.strip().lower()
        use_reasoning = effort not in {"", "off", "none", "false", "0"}

        for _ in range(4):
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": budget,
            }

            if use_reasoning:
                payload["reasoning"] = {"effort": effort}

            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://docutrace.streamlit.app",
                    "X-Title": "DocuTrace",
                },
                json=payload,
                timeout=timeout,
            )

            # Some models reject the reasoning setting: ask again without it.
            if getattr(response, "status_code", 200) == 400 and use_reasoning:
                use_reasoning = False
                continue

            response.raise_for_status()

            data = response.json()

            try:
                choice = data["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError):
                raise ValueError(
                    f"OpenRouter returned an unexpected response: {data}"
                )

            output = str(content or "").strip()

            if output:
                return output

            print(
                "[LLM Debug] Empty answer from",
                data.get("model", model_name),
                "finish_reason:", finish_reason,
                "max_tokens:", budget,
            )

            if finish_reason == "length" and not retried_for_length:
                retried_for_length = True
                budget = max(budget * 3, RETRY_OPENROUTER_TOKENS)
                continue

            break

        raise ValueError(
            "OpenRouter returned an empty answer"
            + (
                " (the model ran out of output tokens while thinking)"
                if finish_reason == "length"
                else ""
            )
            + ". Please try again, or choose a different model in the "
            "app settings."
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

