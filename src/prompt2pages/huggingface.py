"""Hugging Face authentication helpers shared by data commands."""
from __future__ import annotations

import os


def get_hf_token() -> str | None:
    """Return an explicitly configured token or the Hugging Face CLI login token.

    Environment variables take precedence so scripts and CI can supply secrets
    without persisting them to the machine's Hugging Face credentials store.
    The token is returned only to the caller and is never logged here.
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token

    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()
