"""
Document-grounded chat. Provider-agnostic: points at any OpenAI-compatible API
(OpenAI, OpenRouter, local) via env vars. The LLM reasons over the *recognized
text* only — it must never invent document content a blind user can't verify.

Env:
  LLM_API_KEY   (required for live answers)
  LLM_BASE_URL  default https://openrouter.ai/api/v1
  LLM_MODEL     default openai/gpt-4o-mini   (set to the latest GPT you want)
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

def _resolve_provider() -> tuple[str, str, str]:
    """Pick credentials from explicit LLM_* vars, else OpenRouter, else OpenAI."""
    if os.environ.get("LLM_API_KEY"):
        return (os.environ["LLM_API_KEY"],
                os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
                os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    for var in ("OPENROUTER_API_KEY", "OPEN_ROUTER_KEY"):
        if os.environ.get(var):
            return (os.environ[var],
                    os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                    os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"))
    if os.environ.get("OPENAI_API_KEY"):
        return (os.environ["OPENAI_API_KEY"],
                os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
                os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    return ("", "https://api.openai.com/v1", "gpt-4o-mini")


API_KEY, BASE_URL, MODEL = _resolve_provider()
BASE_URL = BASE_URL.rstrip("/")

SYSTEM = (
    "You are a reading assistant for a blind or low-vision user. You are given the "
    "text recognized from a physical Braille page by an OCR system. The recognition "
    "may contain errors. Answer the user's question using ONLY this text. Do not "
    "invent facts that are not supported by the text. If the user asks you to read "
    "it, read it faithfully. If something is unclear or likely a recognition error, "
    "say so plainly rather than guessing. Keep answers concise and speakable."
)


def is_configured() -> bool:
    return bool(API_KEY)


CORRECT_SYS = (
    "You are correcting the output of a Braille OCR system. The text may have "
    "character recognition errors, missing or extra spaces, and missing letters. "
    "Fix obvious recognition errors to produce the most likely intended English "
    "text. ONLY fix recognition errors - do NOT add new facts, words, or sentences "
    "that aren't supported by the input. If the input is gibberish, return it "
    "unchanged. Output ONLY the corrected text, nothing else."
)


def correct(raw_text: str) -> str:
    return clean(raw_text)["corrected"]


CLEAN_SYS = (
    "You clean up the output of a Braille OCR system. Given the raw recognized "
    "text, do two things:\n"
    "1. Fix obvious character-recognition errors and spacing to produce the most "
    "likely intended English text. Do NOT add facts/words not supported by input.\n"
    "2. Judge whether the result is COMPREHENSIBLE — real words forming sensible "
    "text — versus gibberish/noise.\n"
    'Respond ONLY as compact JSON: {"corrected": "<text>", "readable": <true|false>}. '
    "If it's gibberish, set readable=false and return the input as corrected."
)


def clean(raw_text: str) -> dict:
    """Returns {"corrected": str, "readable": bool}. Falls back gracefully so it
    never blocks recognition."""
    raw_text = raw_text.strip()
    if not API_KEY or len(raw_text) < 2:
        return {"corrected": raw_text, "readable": len(raw_text) >= 2}
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": CLEAN_SYS},
                     {"role": "user", "content": raw_text}],
        "temperature": 0.0,
        "max_tokens": 400,
        "response_format": {"type": "json_object"},
    }).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = json.loads(resp.read())["choices"][0]["message"]["content"]
        data = json.loads(content)
        return {"corrected": str(data.get("corrected", raw_text)).strip(),
                "readable": bool(data.get("readable", True))}
    except Exception:
        return {"corrected": raw_text, "readable": True}


def answer(question: str, doc_text: str, history: list[dict] | None = None) -> str:
    if not API_KEY:
        return ("Chat is not configured. Set LLM_API_KEY on the backend to ask "
                "questions about the page.")

    messages = [{"role": "system", "content": SYSTEM}]
    messages.append({
        "role": "system",
        "content": f"Recognized Braille text of the current page:\n\"\"\"\n{doc_text}\n\"\"\"",
    })
    for turn in (history or [])[-6:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 400,
    }).encode()

    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        return f"Chat error {e.code}: {e.read().decode()[:200]}"
    except Exception as e:  # noqa: BLE001
        return f"Chat unavailable: {e}"
