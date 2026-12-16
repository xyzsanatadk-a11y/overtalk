"""Fetch the small speech models into models/ (~40 MB): streaming Hindi ASR, Smart Turn and Silero VAD.
Whisper and OmniVoice download themselves on first use."""
import os
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

os.chdir(Path(__file__).resolve().parent.parent)
os.makedirs("models", exist_ok=True)
for f in list_repo_files("Henil1/indic-lekhan"):
    if not (f.startswith("320ms/") or f in ("tokens.txt", "bpe.model")):
        continue
    if f.endswith(".onnx") and ".int8." not in f:
        continue
    if "joiner" in f and "-hi" not in f:
        continue
    hf_hub_download("Henil1/indic-lekhan", f, local_dir="models/asr")
hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx", local_dir="models/turn")
if not os.path.exists("models/silero_vad.onnx"):
    urllib.request.urlretrieve(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx", "models/silero_vad.onnx")
print("models ready")
