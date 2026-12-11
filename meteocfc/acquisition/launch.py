"""Launch one temporary Binder session and persist its private connection state."""

from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import json
import os


def launch(session_file: Path) -> None:
    started = monotonic()
    request = Request(
        "https://2i2c.mybinder.org/build/gh/binder-examples/requirements/HEAD",
        headers={"Accept": "text/event-stream", "User-Agent": "MeteoCfC HRRR preparation"},
    )
    with urlopen(request, timeout=40) as stream:
        previous_phase = None
        for line in stream:
            if monotonic() - started > 160:
                raise TimeoutError("Binder launch timed out")
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            phase = event.get("phase")
            if phase != previous_phase:
                print("Binder phase:", phase, flush=True)
                previous_phase = phase
            if phase == "failed":
                raise RuntimeError("Binder launch failed")
            if phase == "ready":
                event["launch_seconds"] = monotonic() - started
                with os.fdopen(os.open(session_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                    json.dump(event, file)
                print("Notebook host:", urlsplit(event["url"]).hostname, flush=True)
                return
    raise RuntimeError("Binder ended before the notebook was ready")
