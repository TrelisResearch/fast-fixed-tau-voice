"""Voice-agent adapters (Trelis Cascade, Gemini Live / Duplex, GPT-Live, Fish Realtime, Phonic, Rime Prism, mocks)."""

from fast_fixed_tau_voice.agents.base import AgentEndpoint, AgentOpener, Rejected, StopFinder, Upsampler, VendorSocket
from fast_fixed_tau_voice.agents.fish_realtime import (
    FISH_REALTIME_SYSTEMS,
    FISH_REALTIME_URL,
    FishRealtimeSocket,
    open_fish_realtime_socket,
)
from fast_fixed_tau_voice.agents.gemini_live import (
    GEMINI_SYSTEMS,
    GeminiDuplexSocket,
    GeminiLiveSocket,
    open_gemini_socket,
)
from fast_fixed_tau_voice.agents.gpt_live import GPT_LIVE_SYSTEMS, GptLiveSocket, open_gpt_live_socket
from fast_fixed_tau_voice.agents.mock_agent import MockAgentSocket, open_mock_socket
from fast_fixed_tau_voice.agents.phonic import (
    PHONIC_STS_URL,
    PHONIC_SYSTEMS,
    PhonicSocket,
    open_phonic_socket,
    phonic_strict_schema,
)
from fast_fixed_tau_voice.agents.rime_prism import (
    RIME_PRISM_SYSTEMS,
    RIME_PRISM_URL,
    RimePrismSocket,
    open_rime_prism_socket,
)
from fast_fixed_tau_voice.agents.trelis_cascade import TRELIS_CASCADE_URL, open_trelis_cascade_socket

__all__ = [
    "FISH_REALTIME_SYSTEMS",
    "FISH_REALTIME_URL",
    "GEMINI_SYSTEMS",
    "GPT_LIVE_SYSTEMS",
    "PHONIC_STS_URL",
    "PHONIC_SYSTEMS",
    "RIME_PRISM_SYSTEMS",
    "RIME_PRISM_URL",
    "TRELIS_CASCADE_URL",
    "AgentEndpoint",
    "AgentOpener",
    "FishRealtimeSocket",
    "GeminiDuplexSocket",
    "GeminiLiveSocket",
    "GptLiveSocket",
    "MockAgentSocket",
    "PhonicSocket",
    "Rejected",
    "RimePrismSocket",
    "StopFinder",
    "Upsampler",
    "VendorSocket",
    "open_fish_realtime_socket",
    "open_gemini_socket",
    "open_gpt_live_socket",
    "open_mock_socket",
    "open_phonic_socket",
    "open_rime_prism_socket",
    "open_trelis_cascade_socket",
    "phonic_strict_schema",
]
