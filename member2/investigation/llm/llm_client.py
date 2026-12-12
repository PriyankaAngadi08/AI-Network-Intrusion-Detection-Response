import json
import os
import urllib.request
import urllib.error


OLLAMA_URL = os.getenv("NIDS_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.getenv("NIDS_OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("NIDS_OLLAMA_TIMEOUT_SECONDS", "90"))


def investigate_with_llm(prompt: str) -> dict:
    """Generate a structured investigation using a locally running Ollama model."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must not be empty")

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {details}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Start Ollama and pull {MODEL_NAME}."
        ) from exc

    content = data.get("response", "")
    if not content:
        raise RuntimeError("Ollama returned an empty response")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Ollama did not return valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("The LLM response must be a JSON object")
    return result
