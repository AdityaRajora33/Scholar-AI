"""Thin wrapper around the Gemini API.

The API key is read from the GEMINI_API_KEY environment variable
(loaded from a local .env file). It is never hardcoded.
"""
from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"


def _get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001
        pass
    return default


def _model_name() -> str:
    return _get_secret("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    key = _get_secret("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Set it in .env (local) or Streamlit Secrets (cloud)."
        )
    return genai.Client(api_key=key)


def _generate(prompt: str, config: types.GenerateContentConfig) -> str:
    """Call Gemini with a small retry for rate limit errors (free tiers hit these)."""
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = _client().models.generate_content(
                model=_model_name(), contents=prompt, config=config
            )
            return (resp.text or "").strip()
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                time.sleep(4 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Gemini kept failing after retries: {last_err}")


def ask(prompt: str, system: Optional[str] = None, temperature: float = 0.3) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    return _generate(prompt, config)


def ask_json(prompt: str, system: Optional[str] = None):
    """Ask Gemini for JSON and parse it."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.2,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    text = _generate(prompt, config)
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)
