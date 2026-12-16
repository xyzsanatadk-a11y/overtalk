"""One-time setup. Run with any Python 3.10+:  python scripts/setup.py

Makes two environments and fetches the models:
  .venv       the engine (listening, turn-taking, Whisper, the web page)
  .venv-omni  OmniVoice, Guruji's voice (needs PyTorch; kept apart so the two never clash)

Options:
  --no-voice   skip OmniVoice (Guruji then uses the small robotic sanoTTS voice)
  --cpu        install CPU-only PyTorch even if an NVIDIA GPU is present
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = sys.platform == "win32"
BRAIN = "qwen3.5:4b"


def py(env: Path) -> Path:
    return env / ("Scripts/python.exe" if WIN else "bin/python")


def run(*cmd, **kw) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def make_env(path: Path) -> Path:
    if not py(path).exists():
        print(f"creating {path.name}")
        venv.create(path, with_pip=True)
    run(py(path), "-m", "pip", "install", "-q", "--upgrade", "pip")
    return py(path)


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi"], capture_output=True).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed.")
    gpu = has_nvidia() and not args.cpu
    print(f"NVIDIA GPU: {'yes' if gpu else 'no (everything runs on the CPU, slower)'}")

    print("\n1/4  engine environment (.venv)")
    engine = make_env(ROOT / ".venv")
    run(engine, "-m", "pip", "install", "-q", "-r", "requirements-dev.txt")

    print("\n2/4  speech models (~40 MB)")
    run(engine, "scripts/download_models.py")

    if args.no_voice:
        print("\n3/4  voice: skipped (--no-voice); using the small sanoTTS voice")
        local = ROOT / "config.local.toml"
        if not local.exists():
            local.write_text('[mouth]\nengine = "sanotts"\n', encoding="utf-8")
    else:
        print("\n3/4  Guruji's voice: OmniVoice (.venv-omni, ~3 GB with PyTorch)")
        omni = make_env(ROOT / ".venv-omni")
        index = "https://download.pytorch.org/whl/cu128" if gpu else "https://download.pytorch.org/whl/cpu"
        run(omni, "-m", "pip", "install", "-q", "torch", "torchaudio", "--index-url", index)
        run(omni, "-m", "pip", "install", "-q", "-r", "requirements-omni.txt")
        run(omni, "-c", "from huggingface_hub import snapshot_download; snapshot_download('k2-fsa/OmniVoice')")

    print(f"\n4/4  brain: {BRAIN} through Ollama")
    if shutil.which("ollama"):
        run("ollama", "pull", BRAIN)
    else:
        print(f"  Ollama is not installed. Get it from https://ollama.com, then run:  ollama pull {BRAIN}")

    start = r".\.venv\Scripts\python.exe -m engine" if WIN else ".venv/bin/python -m engine"
    print(f"\nDone. Start Guruji with:\n  {start}\nthen open http://127.0.0.1:8765 in Chrome or Edge.")


if __name__ == "__main__":
    main()
