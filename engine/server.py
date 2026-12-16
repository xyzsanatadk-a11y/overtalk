"""HTTP + WebSocket server: serves the page and runs one live conversation per connection."""
from __future__ import annotations

import asyncio
import json
import logging
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .brain import Brain
from .ears import Ears
from .final_asr import FinalASR
from .floor import Floor, Params
from .mouth import make_mouth
from .session import Session

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("duplex")


def load_config(path: Path = ROOT / "config.toml") -> dict:
    """config.toml, with any settings in config.local.toml (your own machine; never committed) on top."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    local = path.with_name("config.local.toml")
    if local.exists():
        with open(local, "rb") as f:
            for section, values in tomllib.load(f).items():
                cfg.setdefault(section, {}).update(values)
    return cfg


class Models:
    ears: Ears
    mouth: object
    brain: Brain
    final_asr: FinalASR
    lock = asyncio.Lock()  # one conversation at a time (models hold per-stream state)


def create_app(cfg: dict) -> FastAPI:
    models = Models()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        e, m, b = cfg["ears"], cfg["mouth"], cfg["brain"]
        log.info("loading ears…")
        models.ears = Ears(str(ROOT / e["asr_dir"]), str(ROOT / e["vad_model"]), str(ROOT / e["turn_model"]),
                           e.get("vad_threshold", 0.5), e.get("threads", 2))
        log.info("loading whisper (%s)…", e.get("final_model", "large-v3-turbo"))
        models.final_asr = FinalASR(e.get("final_model", "large-v3-turbo"), e.get("final_device", "cuda"),
                                    e.get("final_compute", "int8_float16"))
        log.info("loading mouth (%s)…", m.get("engine", "omnivoice"))
        models.mouth = make_mouth(m)
        models.brain = Brain(b["model"], b["ollama_url"], b.get("temperature", 0.7), b.get("max_tokens", 160),
                             b.get("history_messages", 16))
        log.info("warming brain (%s)…", b["model"])
        try:
            await models.brain.warm()
        except Exception as ex:  # noqa: BLE001
            log.error("Ollama not reachable (%s). Start Ollama and pull %s.", ex, b["model"])
        log.info("ready → http://%s:%s", cfg["server"]["host"], cfg["server"]["port"])
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "web" / "index.html")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        for _ in range(30):  # a page switching from typing to voice reconnects at once: let the old one close
            if not models.lock.locked():
                break
            await asyncio.sleep(0.1)
        if models.lock.locked():
            await ws.send_text(json.dumps({"type": "error", "text": "Another conversation is already open."}))
            await ws.close()
            return
        async with models.lock:
            models.ears.reset_all()
            models.brain.history.clear()
            params = Params(**{k: v for k, v in cfg.get("floor", {}).items() if hasattr(Params, k)})
            s = Session(ws, models.ears, models.mouth, models.brain, Floor(p=params), models.final_asr,
                        save_turns=bool(cfg.get("privacy", {}).get("save_recordings", False)))
            runner = asyncio.create_task(s.run())
            try:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    if msg.get("bytes") is not None:
                        s.on_audio(msg["bytes"])
                    elif msg.get("text"):
                        s.on_message(json.loads(msg["text"]))
            except WebSocketDisconnect:
                pass
            finally:
                s.close()
                runner.cancel()
                log.info("conversation closed")

    return app
