import logging
import sys

import uvicorn

from .server import create_app, load_config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)
cfg = load_config()
uvicorn.run(create_app(cfg), host=cfg["server"]["host"], port=cfg["server"]["port"], log_level="warning")
