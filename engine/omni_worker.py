"""OmniVoice helper process. Runs inside the OmniVoice Python environment (it needs torch), not the engine's.

Protocol on stdin/stdout:
  start:    python omni_worker.py <ref_audio> <ref_text_file> <num_step> <speed>
  ready:    one JSON line {"ready": true, "sr": 24000}
  request:  one JSON line {"text": "...", "lang": "hi" | "en" | "Nepali", "speed": 0.8}
  reply:    one JSON line {"n": <samples>} followed by n float32 little-endian samples
All library chatter goes to stderr so stdout stays a clean channel.
"""
import json
import os
import sys

_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # anything printed by libraries lands on stderr

from huggingface_hub import try_to_load_from_cache  # noqa: E402

if isinstance(try_to_load_from_cache("k2-fsa/OmniVoice", "config.json"), str):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # already downloaded: start without asking the internet

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omnivoice import OmniVoice  # noqa: E402


def main() -> None:
    ref_audio, ref_text_file, steps, speed = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    with open(ref_text_file, encoding="utf-8") as f:
        ref_text = f.read().strip()
    if torch.cuda.is_available():
        device, dtype = "cuda:0", torch.float16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:  # works, but several times slower than real time
        device, dtype = "cpu", torch.float32
    print(f"OmniVoice on {device}", file=sys.stderr)
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=dtype)
    prompt = m.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
    sr = int(getattr(m, "sampling_rate", 24000))

    def gen(text: str, lang: str, spd: float) -> np.ndarray:
        w = m.generate(text=[text], language=[lang], voice_clone_prompt=[prompt], num_step=steps,
                       guidance_scale=2.0, speed=spd)[0]
        return np.asarray(w, dtype="<f4")

    gen("नमस्ते", "hi", speed)  # warm-up
    _out.write((json.dumps({"ready": True, "sr": sr}) + "\n").encode())
    _out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            audio = gen(req["text"], req.get("lang", "hi"), float(req.get("speed", speed)))
        except Exception as e:  # never kill the worker over one bad sentence
            print(f"omni error: {e}", file=sys.stderr, flush=True)
            audio = np.zeros(0, dtype="<f4")
        _out.write((json.dumps({"n": int(len(audio))}) + "\n").encode())
        _out.write(audio.tobytes())
        _out.flush()


if __name__ == "__main__":
    main()
