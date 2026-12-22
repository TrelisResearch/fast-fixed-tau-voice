"""Trelis Cascade (`WS /v1/duplex/speech?model=cascade`) voice agent adapter."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fast_fixed_tau_voice.agents.base import AgentEndpoint, connect_ws

TRELIS_CASCADE_URL = (
    os.environ.get("TRELIS_API_WS_BASE_URL", "wss://api.trelis.com").rstrip("/")
    + "/v1/duplex/speech?model=cascade"
)


def _resolve_trelis_key() -> str:
    key = (os.environ.get("TRELIS_API_KEY") or os.environ.get("TRELIS_COM_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Missing TRELIS_API_KEY environment variable.")
    return key


@asynccontextmanager
async def open_trelis_cascade_socket(endpoint: AgentEndpoint) -> AsyncIterator[Any]:
    """Open a live Trelis Cascade WebSocket speaking the native unified event protocol."""
    key = _resolve_trelis_key()
    async with connect_ws(
        endpoint.url,
        open_timeout=30,
        additional_headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        yield ws
