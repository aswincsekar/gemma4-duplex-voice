"""Ergonomic CLI entry point (`voice-agent`) for Gemma 4 E4B Full-Duplex Voice Agent.

Makes cloning, configuring, diagnosing, and running a hands-free voice agent a 1-command experience:
  - `voice-agent`                          Start default hands-free assistant (v14)
  - `voice-agent --profile logistics`      Start freight dispatch profile
  - `voice-agent --config my_agent.yaml`   Start with your own YAML tool config
  - `voice-agent init`                     Interactive 30-second setup wizard (.env + defaults)
  - `voice-agent doctor`                   Check Apple Silicon, Swift/VPIO, mic, API keys & models
  - `voice-agent profiles`                 List built-in YAML profiles
  - `voice-agent versions`                 List major versions (v1..v14)
  - `voice-agent serve [--port 8080]`      Run the FastAPI / WebSocket server + browser client
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from gemma4_versions import VERSION_SPECS

REPO_ROOT = Path(__file__).resolve().parent

BUILTIN_PROFILES: Dict[str, Tuple[str, str]] = {
    "assistant": ("configs/tools_default.yaml", "General voice assistant (weather, live search, world facts, currency, timers)"),
    "default": ("configs/tools_default.yaml", "Alias for `assistant`"),
    "logistics": ("configs/tools_logistics.yaml", "Freight dispatch assistant (find_loads, book_load, shipment tracking)"),
    "freight": ("configs/tools_logistics.yaml", "Alias for `logistics`"),
    "retail": ("configs/tools_instore_edge.yaml", "In-store edge kiosk / screen-control assistant (zero-TTS capable)"),
    "edge": ("configs/tools_instore_edge.yaml", "Alias for `retail`"),
    "custom": ("configs/tools_custom_example.yaml", "Starter template for your own REST API tools"),
}


def resolve_profile_path(profile_or_path: Optional[str]) -> Optional[str]:
    """Resolve a short profile name (`assistant`, `logistics`, `retail`) or explicit YAML path."""
    if not profile_or_path:
        return None
    raw = str(profile_or_path).strip()
    if not raw or raw.lower() == "all":
        return None
    low = raw.lower()
    if low in BUILTIN_PROFILES:
        cand = REPO_ROOT / BUILTIN_PROFILES[low][0]
        if cand.is_file():
            return str(cand)
        return BUILTIN_PROFILES[low][0]
    p = Path(raw).expanduser()
    if p.is_file():
        return str(p)
    rel = REPO_ROOT / raw
    if rel.is_file():
        return str(rel)
    raise FileNotFoundError(
        f"Unknown profile or missing config file: {profile_or_path!r}. "
        f"Built-in profiles: {', '.join(sorted({'assistant', 'logistics', 'retail', 'custom'}))}"
    )


def _load_dotenv_map(env_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not env_path.is_file():
        return out
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def cmd_profiles() -> int:
    print("Built-in Voice Agent Profiles:\n")
    shown = set()
    for name in ("assistant", "logistics", "retail", "custom"):
        rel, desc = BUILTIN_PROFILES[name]
        if rel in shown:
            continue
        shown.add(rel)
        print(f"  {name:<12} -> {rel}")
        print(f"                 {desc}\n")
    print("Usage:")
    print("  voice-agent --profile logistics")
    print("  voice-agent --config path/to/your_agent.yaml")
    return 0


def cmd_versions() -> int:
    print("Available Gemma 4 E4B Streaming Voice Agent Versions (v1 -> v14):\n")
    for tag in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14"):
        sp = VERSION_SPECS[tag]
        print(f"  {tag:<4} (v{sp.semver:<6}) — {sp.codename}")
        print(f"       {sp.summary}\n")
    return 0


def cmd_doctor() -> int:
    print("=== Gemma 4 Full-Duplex Voice Agent — System Check ===\n")
    arch = f"{platform.system()} {platform.machine()}"
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    print(f"  Platform       : {arch} {'(Apple Silicon MLX ready)' if is_apple_silicon else '(Cloud/CUDA or CPU mode)'}")
    print(f"  Python         : {sys.version.split()[0]}")

    def _pkg(mod: str, dist: Optional[str] = None) -> str:
        try:
            ver = importlib.metadata.version(dist or mod.replace("_", "-"))
            return f"ok ({ver})"
        except importlib.metadata.PackageNotFoundError:
            if importlib.util.find_spec(mod) is not None:
                return "ok (installed)"
            return "missing"

    for mod, dist in (
        ("mlx", "mlx"),
        ("mlx_lm", "mlx-lm"),
        ("mlx_vlm", "mlx-vlm"),
        ("mlx_audio", "mlx-audio"),
        ("onnxruntime", "onnxruntime"),
        ("sounddevice", "sounddevice"),
        ("yaml", "PyYAML"),
        ("huggingface_hub", "huggingface-hub"),
        ("kokoro", "kokoro"),
    ):
        print(f"  Package {mod:<15}: {_pkg(mod, dist)}")

    swift = shutil.which("swiftc")
    print(f"  Swift (VPIO)   : {swift if swift else 'not found (will fall back to sounddevice mic)'}")

    env_path = Path.cwd() / ".env"
    if not env_path.is_file():
        env_path = REPO_ROOT / ".env"
    env_map = _load_dotenv_map(env_path)
    has_gem = bool(os.environ.get("GEMINI_API_KEY") or env_map.get("GEMINI_API_KEY"))
    has_oai = bool(os.environ.get("OPENAI_API_KEY") or env_map.get("OPENAI_API_KEY"))
    print(f"  GEMINI_API_KEY : {'configured (Gemini 3.5 Flash-Lite escalation + SWM compiler enabled)' if has_gem else 'not set (runs 100% local; add key in .env for async cloud escalation)'}")
    print(f"  OPENAI_API_KEY : {'configured (live web_search)' if has_oai else 'not set (uses DuckDuckGo / Wikidata fallback)'}")

    local_lora = REPO_ROOT / "artifacts" / "gemma4_v10_dialogue_lora" / "adapters.safetensors"
    print(
        f"  v10 LoRA       : {'local (' + str(local_lora.parent) + ')' if local_lora.is_file() else 'auto-downloads from Hugging Face (aswincsekar/gemma4-e4b-voice-lora) on first run'}"
    )
    print("\nTry running:")
    print("  voice-agent --profile assistant")
    print("  voice-agent --profile logistics --tts kokoro   # lower RAM (~3.9 GB)")
    return 0


def cmd_init() -> int:
    print("=== Gemma 4 Full-Duplex Voice Agent — Quick Setup ===\n")
    env_path = Path.cwd() / ".env"
    existing = _load_dotenv_map(env_path)

    default_prof = existing.get("VOICE_AGENT_PROFILE", "assistant")
    default_tts = existing.get("VOICE_AGENT_TTS", "auto")
    default_lang = existing.get("VOICE_AGENT_LANG", "auto")

    prof = input(f"Default profile [assistant / logistics / retail] ({default_prof}): ").strip() or default_prof
    tts = input(f"Default TTS [auto (Maya2 12-lang) / kokoro (low-RAM EN+HI)] ({default_tts}): ").strip() or default_tts
    lang = input(f"Default language [auto / en / hi / ta] ({default_lang}): ").strip() or default_lang
    gem_key = input("Optional GEMINI_API_KEY for async escalation & SWM compiler (Enter to skip/keep): ").strip()
    if not gem_key:
        gem_key = existing.get("GEMINI_API_KEY", "")

    lines = [
        "# Generated by `voice-agent init`",
        f"VOICE_AGENT_PROFILE={prof}",
        f"VOICE_AGENT_TTS={tts}",
        f"VOICE_AGENT_LANG={lang}",
        f"ESCALATION_MODEL={existing.get('ESCALATION_MODEL', 'gemini-3.5-flash-lite')}",
    ]
    if gem_key:
        lines.append(f"GEMINI_API_KEY={gem_key}")
    else:
        lines.append("# GEMINI_API_KEY=your_key_here")
    if existing.get("OPENAI_API_KEY"):
        lines.append(f"OPENAI_API_KEY={existing['OPENAI_API_KEY']}")

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {env_path}")
    print(f"Start talking now with:\n  voice-agent --profile {prof}" + (f" --tts {tts}" if tts != "auto" else ""))
    return 0


def cmd_serve(extra_args: List[str]) -> int:
    p = argparse.ArgumentParser(prog="voice-agent serve")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1; use 0.0.0.0 for LAN/Docker)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-p", "--profile", "--config", dest="profile", default=os.environ.get("VOICE_AGENT_PROFILE", "assistant"))
    p.add_argument("--tts", default=os.environ.get("TTS_BACKEND", "auto"), choices=["auto", "maya2", "kokoro", "none", "mock"], help="TTS backend (default: auto -> Maya2-Native)")
    p.add_argument("--backend", default=os.environ.get("VOICE_ENGINE_BACKEND", "auto"), choices=["auto", "mlx", "cuda", "mock"], help="Inference backend (auto selects MLX on Apple Silicon, CUDA on Linux)")
    p.add_argument("--mock", action="store_true", help="Run in lightweight mock mode (no GPU/MLX required)")
    p.add_argument("--open", dest="open_browser", action="store_true", help="Open http://localhost:<port> in your browser")
    ns = p.parse_args(extra_args)

    cfg_path = resolve_profile_path(ns.profile)
    env = dict(os.environ)
    if cfg_path:
        env["TOOLS_CONFIG"] = cfg_path
    if ns.mock or ns.backend == "mock":
        env["VOICE_ENGINE_MOCK"] = "1"
        env["VOICE_ENGINE_BACKEND"] = "mock"
    else:
        env["VOICE_ENGINE_BACKEND"] = ns.backend
    if ns.tts != "auto":
        env["TTS_BACKEND"] = ns.tts
    browser_url = f"http://localhost:{ns.port}"
    cmd = [sys.executable, "-m", "uvicorn", "cloud.server:app", "--host", ns.host, "--port", str(ns.port)]
    print(
        f"[voice-agent serve] Open {browser_url} in Chrome/Safari "
        f"(bind={ns.host}:{ns.port} | backend={'mock' if ns.mock else ns.backend} | config={cfg_path or 'all'})",
        flush=True,
    )
    if ns.open_browser:
        import threading
        import time
        import webbrowser

        def _open_later() -> None:
            time.sleep(1.5)
            webbrowser.open(browser_url)

        threading.Thread(target=_open_later, daemon=True).start()
    return subprocess.call(cmd, env=env)


def build_runner_argv(argv: List[str]) -> List[str]:
    """Translate ergonomic `voice-agent` flags (`-p/--profile/--config`) into runner flags."""
    env_map = _load_dotenv_map(Path.cwd() / ".env")
    out: List[str] = []
    has_tools_cfg = False
    has_tts = False
    has_lang = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("-p", "--profile", "--config") and i + 1 < len(argv):
            resolved = resolve_profile_path(argv[i + 1])
            if resolved:
                out.extend(["--tools_config", resolved])
            has_tools_cfg = True
            i += 2
            continue
        if tok.startswith(("--profile=", "--config=")):
            _, val = tok.split("=", 1)
            resolved = resolve_profile_path(val)
            if resolved:
                out.extend(["--tools_config", resolved])
            has_tools_cfg = True
            i += 1
            continue
        if tok == "--tools_config" or tok.startswith("--tools_config="):
            has_tools_cfg = True
        elif tok == "--tts" or tok.startswith("--tts="):
            has_tts = True
        elif tok == "--lang" or tok.startswith("--lang="):
            has_lang = True
        out.append(tok)
        i += 1

    if not has_tools_cfg:
        default_prof = os.environ.get("VOICE_AGENT_PROFILE") or env_map.get("VOICE_AGENT_PROFILE") or "assistant"
        resolved = resolve_profile_path(default_prof)
        if resolved:
            out.extend(["--tools_config", resolved])
    if not has_tts:
        default_tts = os.environ.get("VOICE_AGENT_TTS") or env_map.get("VOICE_AGENT_TTS")
        if default_tts and default_tts != "auto":
            out.extend(["--tts", default_tts])
    if not has_lang:
        default_lang = os.environ.get("VOICE_AGENT_LANG") or env_map.get("VOICE_AGENT_LANG")
        if default_lang and default_lang != "auto":
            out.extend(["--lang", default_lang])
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nRun `voice-agent run --help` for all low-level streaming/audio/model flags.")
        return 0
    if args and args[0] == "init":
        return cmd_init()
    if args and args[0] == "doctor":
        return cmd_doctor()
    if args and args[0] == "profiles":
        return cmd_profiles()
    if args and args[0] == "versions":
        return cmd_versions()
    if args and args[0] == "serve":
        return cmd_serve(args[1:])
    if args and args[0] == "run":
        args = args[1:]

    forwarded = build_runner_argv(args)
    import live_gemma4_streaming_duplex as runner

    old_argv = sys.argv
    try:
        sys.argv = ["live_gemma4_streaming_duplex.py", *forwarded]
        runner.main()
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
