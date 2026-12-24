"""High-level Python SDK (`VoiceAgent`) for embedding Gemma 4 E4B Full-Duplex Voice Agent.

Provides a clean programmatic interface to the streaming MLX engine, declarative YAML tools,
Symbolic World Model, and v14 Speculative Listening without requiring the interactive CLI loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from agents.background_worker import build_default_task_manager
from agents.bg_orchestrator import BackgroundAgentOrchestrator, ProactiveDeliveryQueue, register_v3_v4_tools
from agents.symbolic_world_model import SessionWorldState, SymbolicWorldModel, WorldModelConfig, register_world_model_tools
from agents.tool_config import apply_tool_config_to_manager, load_tool_config, render_fast_path_prompt_section
from cli import resolve_profile_path
from gemma4_versions import resolve_lora_adapter, resolve_version


@dataclass
class VoiceReply:
    """Structured result from a single `VoiceAgent.ask_audio` or `VoiceAgent.ask_text` turn."""

    text: str
    spoken: str = ""
    ttft_ms: float = 0.0
    decode_tok_per_sec: float = 0.0
    cmds: List[Dict[str, Any]] = field(default_factory=list)
    speculative: Optional[Dict[str, Any]] = None
    ignored: bool = False


class _MockStreamingEngine:
    """Lightweight CPU-only mock engine for SDK tests & offline integration without Apple Silicon GPU."""

    def __init__(self, system_prompt: str = "") -> None:
        self.system_prompt = system_prompt
        self.kv_seq_len = max(1, len(system_prompt.split()))
        self._audio_turn_open = False
        self._samples = 0

    def set_system_prompt(self, prompt: str) -> float:
        self.system_prompt = prompt
        self.kv_seq_len = max(1, len(prompt.split()))
        return 0.1

    def reset_conversation(self) -> None:
        self._audio_turn_open = False
        self._samples = 0

    def begin_user_audio_turn(self, prefix_text: str = "") -> None:
        self._audio_turn_open = True
        self._samples = 0

    def stream_user_audio_chunk(self, pcm_16k: np.ndarray, min_tokens: int = 4) -> tuple[int, float]:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        self._samples += int(arr.size)
        return max(0, arr.size // 640), 0.1

    def stream_reply_from_text_turn(self, text: str, **kwargs: Any):
        reply = f"Mock reply to: {text}"
        self.kv_seq_len += len(text.split()) + len(reply.split())
        yield type("_Step", (), {"token_id": 1, "text_piece": reply})()
        return {"text": reply, "ttft_ms": 0.5, "decode_tok_per_sec": 120.0}

    def finish_user_audio_with_speculative_listening(self, **kwargs: Any):
        dur_s = self._samples / 16000.0
        reply = f"Mock audio reply ({dur_s:.2f}s heard)."
        self._audio_turn_open = False
        self.kv_seq_len += 12
        yield type("_Step", (), {"token_id": 1, "text_piece": reply})()
        return {
            "text": reply,
            "ttft_ms": 0.0,
            "decode_tok_per_sec": 200.0,
            "speculative": {"mode": "zero_pass_commit", "drafted_tokens": 6, "mat": 6.0},
        }

    def finish_user_audio_and_start_reply(self, **kwargs: Any):
        return (yield from self.finish_user_audio_with_speculative_listening(**kwargs))

    def close(self) -> None:
        pass


class VoiceAgent:
    """Embeddable Python SDK for Gemma 4 E4B Full-Duplex Voice Agent (`v14`).

    Args:
        profile: Built-in profile name (`"assistant"`, `"logistics"`, `"retail"`) or path to YAML config.
        version: Version tag (`"v14"` default).
        lang: Language lock (`"auto"`, `"en"`, `"hi"`, `"ta"`).
        model: Hugging Face model ID or local MLX checkpoint directory.
        adapter: LoRA adapter path, HF repo ID, or `"none"` for base Gemma 4 E4B.
        on_tool_result: Optional callback `(task_id, tool_name, result_dict)` for async tool completions.
        mock: If True, runs with a lightweight mock backend (no GPU/weights required; great for tests).
    """

    def __init__(
        self,
        *,
        profile: Optional[str] = "assistant",
        version: str = "v14",
        lang: str = "auto",
        model: Optional[str] = None,
        adapter: Optional[str] = None,
        on_tool_result: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        mock: bool = False,
    ) -> None:
        from dialogue_v9 import build_v10_compact_prompt

        self.spec = resolve_version(version)
        self.lang = lang
        self.mock = bool(mock)
        self._closed = False

        cfg_path = resolve_profile_path(profile) if profile else None
        self.tool_bundle = load_tool_config(cfg_path) if cfg_path else None
        self.delivery_queue = ProactiveDeliveryQueue(normal_idle_s=0.0, urgent_idle_s=0.0)
        self.orchestrator = BackgroundAgentOrchestrator(self.delivery_queue)

        wm_cfg = (
            self.tool_bundle.world_model
            if self.tool_bundle is not None
            else WorldModelConfig(enabled=self.spec.symbolic_world_model)
        )
        wm_profile = self.tool_bundle.profile if self.tool_bundle is not None else "assistant"
        self.world_model: Optional[SymbolicWorldModel] = (
            SymbolicWorldModel(profile=wm_profile, config=wm_cfg) if wm_cfg.enabled else None
        )
        self.session_state: Optional[SessionWorldState] = (
            SessionWorldState(session_id="sdk") if self.world_model is not None else None
        )

        def _handle_result(tid: str, name: str, res: Dict[str, Any]) -> None:
            if self.world_model is not None:
                self.world_model.observe_tool_result(name, res, session_state=self.session_state)
            self.delivery_queue.push(tid, name, res, priority="normal")
            if on_tool_result is not None:
                on_tool_result(tid, name, res)

        self.task_mgr = build_default_task_manager(on_result=_handle_result)
        register_v3_v4_tools(self.task_mgr, orchestrator=self.orchestrator, enable_v5_pipeline=True)
        if self.world_model is not None:
            register_world_model_tools(self.task_mgr, self.world_model, session_state=self.session_state)

        custom_sec = ""
        persona_hint = ""
        if self.tool_bundle is not None:
            self.tools_info = apply_tool_config_to_manager(self.task_mgr, self.tool_bundle)
            custom_sec = render_fast_path_prompt_section(self.task_mgr, self.tool_bundle)
            persona_hint = self.tool_bundle.persona_hint
        else:
            self.tools_info = {"profile": "all", "active_tools": list(self.task_mgr._specs.keys())}

        wm_sec = (
            self.world_model.render_prompt_context(session_state=self.session_state)
            if self.world_model is not None
            else ""
        )
        self.system_prompt = build_v10_compact_prompt(
            lang=lang,
            custom_tools_section=custom_sec,
            persona_hint=persona_hint,
            enable_escalation=self.spec.async_escalation,
            world_model_section=wm_sec,
        )

        if self.mock:
            self.engine: Any = _MockStreamingEngine(system_prompt=self.system_prompt)
        else:
            from gemma4_streaming_engine import DEFAULT_GEMMA4_E4B_MODEL, StreamingGemma4VoiceEngine

            eff_adapter = resolve_lora_adapter(adapter, default_local=self.spec.default_adapter_path)
            self.engine = StreamingGemma4VoiceEngine(
                model_id=model or DEFAULT_GEMMA4_E4B_MODEL,
                adapter_path=eff_adapter,
                mmap_ple=True,
                strip_vision=True,
                system_prompt=self.system_prompt,
            )

    def ask_text(
        self,
        text: str,
        *,
        max_tokens: int = 140,
        temperature: Optional[float] = None,
    ) -> VoiceReply:
        """Send a text turn and collect the complete reply."""
        temp = self.spec.default_temperature if temperature is None else float(temperature)
        gen = self.engine.stream_reply_from_text_turn(
            text,
            max_tokens=max_tokens,
            temperature=temp,
            top_p=self.spec.default_top_p,
            repetition_penalty=self.spec.decode_repetition_penalty,
        )
        pieces: List[str] = []
        stats: Dict[str, Any] = {}
        try:
            while True:
                step = next(gen)
                if getattr(step, "text_piece", ""):
                    pieces.append(step.text_piece)
        except StopIteration as stop:
            stats = stop.value or {}
        full = stats.get("text") or "".join(pieces)
        return VoiceReply(
            text=full,
            spoken=full,
            ttft_ms=float(stats.get("ttft_ms", 0.0)),
            decode_tok_per_sec=float(stats.get("decode_tok_per_sec", 0.0)),
        )

    def ask_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        max_tokens: int = 140,
        chunk_ms: int = 160,
        temperature: Optional[float] = None,
        speculative: Optional[bool] = None,
        on_clause: Optional[Callable[[str], None]] = None,
    ) -> VoiceReply:
        """Stream a 16 kHz mono float32 waveform directly into Gemma 4 E4B (zero STT!)."""
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        hop = max(640, int(16000 * chunk_ms / 1000))
        min_tok = max(1, chunk_ms // 40)
        self.engine.begin_user_audio_turn()
        for pos in range(0, wav.size, hop):
            self.engine.stream_user_audio_chunk(wav[pos : pos + hop], min_tokens=min_tok)

        use_spec = self.spec.speculative_listening if speculative is None else bool(speculative)
        temp = self.spec.default_temperature if temperature is None else float(temperature)
        if self.mock:
            gen = (
                self.engine.finish_user_audio_with_speculative_listening(max_tokens=max_tokens, temperature=temp)
                if use_spec
                else self.engine.finish_user_audio_and_start_reply(max_tokens=max_tokens, temperature=temp)
            )
            pieces: List[str] = []
            stats: Dict[str, Any] = {}
            try:
                while True:
                    step = next(gen)
                    if getattr(step, "text_piece", ""):
                        pieces.append(step.text_piece)
            except StopIteration as stop:
                stats = stop.value or {}
            full = str(stats.get("text") or "".join(pieces))
            if on_clause is not None and full:
                on_clause(full)
            return VoiceReply(
                text=full,
                spoken=full,
                ttft_ms=float(stats.get("ttft_ms", 0.0)),
                decode_tok_per_sec=float(stats.get("decode_tok_per_sec", 0.0)),
                speculative=stats.get("speculative"),
            )

        from live_gemma4_streaming_duplex import _run_multihop_turn

        stats = _run_multihop_turn(
            self.engine,
            self.task_mgr,
            max_tokens=max_tokens,
            temperature=temp,
            top_p=self.spec.default_top_p,
            repetition_penalty=self.spec.decode_repetition_penalty,
            tool_temperature=self.spec.tool_temperature if self.spec.dual_temp_sampling else None,
            on_clause=on_clause,
            world_model=self.world_model,
            session_state=self.session_state,
            use_speculative=use_spec,
        )
        return VoiceReply(
            text=str(stats.get("text", "")),
            spoken=str(stats.get("spoken", "")),
            ttft_ms=float(stats.get("ttft_ms", 0.0)),
            decode_tok_per_sec=float(stats.get("decode_tok_per_sec", 0.0)),
            cmds=list(stats.get("cmds") or []),
            speculative=stats.get("speculative"),
            ignored=bool(stats.get("ignored", False)),
        )

    def reset(self) -> None:
        self.engine.reset_conversation()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.close()

    def __enter__(self) -> "VoiceAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
