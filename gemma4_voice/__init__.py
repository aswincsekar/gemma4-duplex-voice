"""Clean public Python SDK for Gemma 4 E4B Full-Duplex Voice Agent (`v14`).

Example:
    from gemma4_voice import VoiceAgent

    with VoiceAgent(profile="assistant") as agent:
        reply = agent.ask_text("What's the weather in Tokyo?")
        print(reply.text, reply.ttft_ms)
"""

from __future__ import annotations

from agents.duplex_overlap import FullDuplexOverlapController
from agents.eot_detector import EoTDecision, SemanticEoTDetector
from agents.speculative_listening import HypothesisPool, SpeculativeDraft, SpeculativeStats
from agents.symbolic_world_model import SessionWorldState, SymbolicWorldModel
from agents.tool_config import ToolConfigBundle, load_tool_config
from audio.speculative_tts import SpeculativeTTSBuffer
from audio.vad import FastSileroVAD
from gemma4_versions import VERSION_SPECS, VoiceAgentVersionSpec, format_version_banner, resolve_version
from gemma4_voice.sdk import VoiceAgent, VoiceReply

__version__ = "14.0.0"

__all__ = [
    "__version__",
    "VoiceAgent",
    "VoiceReply",
    "VoiceAgentVersionSpec",
    "VERSION_SPECS",
    "resolve_version",
    "format_version_banner",
    "ToolConfigBundle",
    "load_tool_config",
    "SymbolicWorldModel",
    "SessionWorldState",
    "FullDuplexOverlapController",
    "EoTDecision",
    "SemanticEoTDetector",
    "SpeculativeTTSBuffer",
    "HypothesisPool",
    "SpeculativeDraft",
    "SpeculativeStats",
    "FastSileroVAD",
]
