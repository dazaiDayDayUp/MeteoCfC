"""Control one temporary Binder session through Jupyter's authenticated API."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, getproxies, proxy_bypass, urlopen
from uuid import uuid4
from base64 import b64encode
import json
import os
import re
import zlib

SOURCE = Path(__file__).with_name("cloud_worker.py")
HOST = "hub.2i2c.mybinder.org"

import websocket
from websocket import WebSocketBadStatusException, WebSocketException


class Remote:
    def __init__(self, session_file: Path):
        self.session_file = session_file
        saved = json.loads(session_file.read_text())
        parsed = urlsplit(saved["url"])
        if parsed.scheme != "https" or parsed.hostname != HOST:
            raise ValueError("Unexpected Binder host")
        if not getproxies().get("https") or proxy_bypass(HOST):
            raise OSError("The local VPN HTTPS proxy is unavailable")
        self.path = parsed.path.rstrip("/")
        self.base = "https://" + HOST + self.path + "/"
        self.auth = "token " + saved["token"]
        self.job = saved.get("job")
        self.origin = saved.get("origin")
        self.kernel = saved.get("kernel")

    def request(self, path, method="GET", data=None, timeout=25):
        headers = {"Authorization": self.auth, "Accept-Encoding": "identity", "Cache-Control": "no-cache"}
        body = None
        if data is not None:
            body = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        return urlopen(Request(self.base + path, data=body, headers=headers, method=method), timeout=timeout)

    def api(self, path, method="GET", data=None, limit=1_000_000):
        with self.request(path, method, data) as response:
            content = response.read(limit + 1)
        if len(content) > limit:
            raise ValueError("Unexpectedly large Jupyter response")
        return content

    def put(self, title, text):
        self.api("api/contents/" + title, "PUT", {"type": "file", "format": "text", "content": text})

    def save(self):
        saved = json.loads(self.session_file.read_text())
        saved.update(job=self.job, kernel=self.kernel, origin=self.origin)
        temp = self.session_file.with_suffix(".tmp")
        descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as file:
            json.dump(saved, file)
        temp.replace(self.session_file)

    def reset_job(self):
        if not self.job or not re.fullmatch(r"meteocfc-[0-9a-f]{12}", self.job):
            raise ValueError("Unexpected cloud job name")
        code = f"JOB={self.job!r}\n" + """
from pathlib import Path
import os, shutil, signal, time
root = Path.cwd().resolve() / JOB
pid_file = root / "pid"
if pid_file.is_file():
    pid = int(pid_file.read_text())
    cmdline = Path(f"/proc/{pid}/cmdline")

    def worker_running():
        try:
            return os.fsencode(root) in cmdline.read_bytes().split(b"\\0")
        except (FileNotFoundError, ProcessLookupError):
            return False

    if worker_running():
        try:
            if os.getpgid(pid) != pid:
                raise RuntimeError("Cloud worker has an unexpected process group")
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 8
        while worker_running() and time.monotonic() < deadline:
            time.sleep(0.1)
        if worker_running():
            raise RuntimeError("Previous cloud worker did not stop")
if root.is_dir():
    shutil.rmtree(root)
"""
        try:
            self.execute(code)
        except HTTPError as error:
            if error.code != 404:
                raise
            self.kernel = None
            self.ensure_kernel()
            self.execute(code)
        self.job = self.origin = None
        self.save()

    def ensure_kernel(self):
        if self.kernel is None:
            self.kernel = json.loads(self.api("api/kernels", "POST", {"name": "python3"}))["id"]
            self.save()

    def start(self, plan, parallel, streams, compression_level, origin):
        self.ensure_kernel()
        if self.job is None:
            self.job = "meteocfc-" + uuid4().hex[:12]
        self.origin = origin
        self.save()
        source = SOURCE.read_text()
        packed_plan = b64encode(zlib.compress(json.dumps(plan, separators=(",", ":")).encode())).decode()
        bootstrap = """
from pathlib import Path
from subprocess import Popen, STDOUT
from base64 import b64decode
import os, sys, zlib
root = Path(JOB).resolve()
root.mkdir()
(root / "cloud_worker.py").write_text(SOURCE)
(root / "plan.json").write_bytes(zlib.decompress(b64decode(PLAN)))
(root / "ack.json").write_text('{"cycles":[],"errors":[]}')
deps = root / "deps"
env = dict(os.environ)
env.update(PYTHONPATH=str(deps), PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
command = ('set -e; "$1" -m pip --disable-pip-version-check install --quiet '
           '--only-binary=:all: --target "$2" eccodes==2.48.0 requests zstandard; '
           'exec "$1" "$3/cloud_worker.py" "$3" --parallel "$4" --streams "$5" --compression-level "$6"')
with (root / "worker.log").open("ab") as log:
    child = Popen(["sh", "-c", command, "worker", sys.executable, str(deps), str(root),
                   str(PARALLEL), str(STREAMS), str(LEVEL)], stdin=-3, stdout=log, stderr=STDOUT,
                  start_new_session=True, env=env)
(root / "pid").write_text(str(child.pid))
"""
        code = (f"JOB={self.job!r}\nSOURCE={source!r}\nPLAN={packed_plan!r}\n"
                f"PARALLEL={parallel}\nSTREAMS={streams}\nLEVEL={compression_level}\n" + bootstrap)
        self.execute(code)

    def execute(self, code, expression=None):
        message_id = uuid4().hex
        message = {
            "header": {"msg_type": "execute_request", "msg_id": message_id, "session": uuid4().hex,
                       "username": "meteocfc", "date": datetime.now(timezone.utc).isoformat(), "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": True, "store_history": False,
                        "user_expressions": {"value": expression} if expression else {},
                        "allow_stdin": False, "stop_on_error": True},
        }
        try:
            connection = websocket.create_connection(
                f"wss://{HOST}{self.path}/api/kernels/{self.kernel}/channels",
                header=["Authorization: " + self.auth], origin="https://" + HOST, timeout=15,
            )
        except WebSocketBadStatusException as error:
            raise HTTPError(self.base, error.status_code, "Jupyter control connection rejected",
                            error.resp_headers, None) from None
        with closing(connection) as socket:
            socket.send(json.dumps(message))
            deadline = monotonic() + 45
            try:
                while monotonic() < deadline:
                    event = json.loads(socket.recv())
                    if event.get("parent_header", {}).get("msg_id") != message_id:
                        continue
                    if event["header"]["msg_type"] == "execute_reply":
                        if event["content"]["status"] != "ok":
                            raise RuntimeError(event["content"].get("evalue", "Cloud execution failed"))
                        return event["content"].get("user_expressions", {}).get("value")
            except WebSocketException as error:
                raise OSError("Jupyter control connection interrupted") from error
            raise TimeoutError("Cloud worker setup did not acknowledge start")

    def state(self):
        return json.loads(self.api(f"files/{self.job}/status.json", limit=50_000))

    def acknowledge(self, cycles, errors):
        self.put(f"{self.job}/ack.json", json.dumps({"cycles": cycles, "errors": errors}))

    def close(self):
        try:
            self.api("api/shutdown", "POST", {})
        except OSError:
            if self.kernel:
                try:
                    self.api(f"api/kernels/{self.kernel}", "DELETE")
                except OSError:
                    pass
        self.session_file.unlink(missing_ok=True)
