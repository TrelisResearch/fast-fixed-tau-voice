"""Voice-agent adapters (Trelis Cascade, Gemini Live / Duplex, OpenAI GPT-Live, and deterministic mocks)."""

from fast_fixed_tau_voice.agents.base import AgentEndpoint, AgentOpener, Rejected, StopFinder, Upsampler, VendorSocket
from fast_fixed_tau_voice.agents.gemini_live import (
    GEMINI_SYSTEMS,
    GeminiDuplexSocket,
    GeminiLiveSocket,
    open_gemini_socket,
)
from fast_fixed_tau_voice.agents.gpt_live import GPT_LIVE_SYSTEMS, GptLiveSocket, open_gpt_live_socket
from fast_fixed_tau_voice.agents.mock_agent import MockAgentSocket, open_mock_socket
from fast_fixed_tau_voice.agents.trelis_cascade import TRELIS_CASCADE_URL, open_trelis_cascade_socket

__all__ = [
    "GEMINI_SYSTEMS",
    "GPT_LIVE_SYSTEMS",
    "TRELIS_CASCADE_URL",
    "AgentEndpoint",
    "AgentOpener",
    "GeminiDuplexSocket",
    "GeminiLiveSocket",
    "GptLiveSocket",
    "MockAgentSocket",
    "Rejected",
    "StopFinder",
    "Upsampler",
    "VendorSocket",
    "open_gemini_socket",
    "open_gpt_live_socket",
    "open_mock_socket",
    "open_trelis_cascade_socket",
]
