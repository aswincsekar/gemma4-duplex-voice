"""Unit tests for the ergonomic `voice-agent` CLI, profile resolver, HF LoRA resolver, and playback helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio.playback import StreamingAudioPlayer, clean_for_tts, rms_dbfs
import cli
from gemma4_versions import resolve_lora_adapter


def test_profile_resolution_and_runner_argv():
    for name in ("assistant", "default", "logistics", "freight", "retail", "edge", "custom"):
        p = cli.resolve_profile_path(name)
        assert p is not None and Path(p).is_file(), f"Profile {name!r} did not resolve to existing file: {p}"

    assert cli.resolve_profile_path("all") is None
    with pytest.raises(FileNotFoundError):
        cli.resolve_profile_path("nonexistent_profile_xyz")

    forwarded = cli.build_runner_argv(["--profile", "logistics", "--tts", "kokoro"])
    assert "--tools_config" in forwarded
    assert any("tools_logistics.yaml" in x for x in forwarded)
    assert "--tts" in forwarded and "kokoro" in forwarded


def test_cli_info_subcommands(capsys):
    assert cli.main(["profiles"]) == 0
    out_p = capsys.readouterr().out
    assert "logistics" in out_p and "assistant" in out_p

    assert cli.main(["versions"]) == 0
    out_v = capsys.readouterr().out
    assert "v12" in out_v and "v1" in out_v

    assert cli.main(["doctor"]) == 0
    out_d = capsys.readouterr().out
    assert "Platform" in out_d and "v10 LoRA" in out_d


def test_lora_adapter_resolution_and_base_fallback(tmp_path, monkeypatch):
    # Explicit 'none' disables LoRA
    assert resolve_lora_adapter("none", default_local="artifacts/gemma4_v10_dialogue_lora", allow_download=False) is None

    # Env override disables LoRA
    monkeypatch.setenv("VOICE_AGENT_NO_LORA", "1")
    assert resolve_lora_adapter(None, default_local=str(tmp_path), allow_download=False) is None
    monkeypatch.delenv("VOICE_AGENT_NO_LORA")

    # Local directory resolves immediately without downloading
    local_dir = tmp_path / "my_lora"
    local_dir.mkdir()
    assert resolve_lora_adapter(None, default_local=str(local_dir), allow_download=False) == str(local_dir)
    assert resolve_lora_adapter(str(local_dir), allow_download=False) == str(local_dir)

    # Missing local dir with download disabled gracefully falls back to None (base Gemma 4 E4B)
    assert resolve_lora_adapter(None, default_local=str(tmp_path / "missing"), allow_download=False) is None


def test_extracted_playback_helpers():
    assert clean_for_tts("India won in 2026.\n2. Great match!") == "India won in 2026. Great match!"
    silence = np.zeros(480, dtype=np.float32)
    assert rms_dbfs(silence) < -100.0

    player = StreamingAudioPlayer()
    tone = (0.2 * np.sin(np.linspace(0.0, 20.0, 2400, dtype=np.float32))).astype(np.float32)
    player.enqueue(tone, "Hello world")
    assert player.is_speaking is True
    blk = player.read_block(960)
    assert blk.shape == (960,) and rms_dbfs(blk) > -40.0
    heard = player.interrupt()
    assert isinstance(heard, str)
