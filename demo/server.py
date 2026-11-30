"""Browser demo: upload a picture, the Wasm guest classifies it through WebNN (Wasmtime + rustnn).

Each backend is one long-running host process with the guest in serve mode: the guest builds the graph once, then
reads image paths on stdin and answers with one JSON line each. This server only passes pictures in and answers out;
all ML work happens behind the guest's `wasi:nn/webnn` import. Python standard library only.

    python3 server.py [--port 8000] [--trtx]      (use demo/run.sh, which builds everything first)
"""
import argparse
import json
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # the repository, preopened for the guest as "."; guest paths are relative to it
UPLOADS = HERE / "uploads"
GUEST = ROOT / "guest/target/wasm32-wasip3/release/guest.wasm"
SAMPLE = ROOT / "fixture/dog.jpg"
LABELS = ROOT / "fixture/imagenet-labels.txt"
MAX_UPLOAD = 20 * 1024 * 1024


def guest_path(path: Path) -> str:
    return str(path.relative_to(ROOT))


class Backend:
    """One host process (Wasmtime + rustnn with one backend) running the guest in serve mode."""

    def __init__(self, id: str, label: str, host: Path):
        self.id, self.label, self.host = id, label, host
        self.state, self.device, self.error = "starting", None, None
        self.build_ms = self.warmup_ms = None
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.stderr_tail: list[str] = []
        threading.Thread(target=self.start, daemon=True).start()

    def log(self, message: str):
        print(f"==> [demo] {self.label}: {message}", flush=True)

    def info(self) -> dict:
        keys = ("id", "label", "state", "device", "error", "build_ms", "warmup_ms")
        return {key: getattr(self, key) for key in keys}

    def start(self):
        self.state, self.error = "starting", None
        self.log("starting the host, building the graph...")
        model = ROOT / "models" / "mobilenetv2-12.webnn"   # written by ../run.sh
        cmd = [str(self.host), str(GUEST), str(ROOT), guest_path(model),
               guest_path(model.with_suffix(".safetensors")), "-", guest_path(LABELS)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1)
        threading.Thread(target=self.read_stderr, daemon=True).start()
        line = self.proc.stdout.readline()
        if not line:
            return self.fail("host exited while building the graph")
        self.build_ms = json.loads(line)["build_ms"]
        # Warm up with the sample picture: some backends (TensorRT-RTX) do most of their work on the first dispatch,
        # and that should not hit the first upload.
        self.state = "warming up"
        self.log(f"graph built in {self.build_ms:.0f} ms; warming up on the sample picture...")
        start = time.perf_counter()
        answer = self.ask(guest_path(SAMPLE))
        if answer is None or "error" in answer:
            return self.fail((answer or {}).get("error", "host exited during warm-up"))
        self.warmup_ms = (time.perf_counter() - start) * 1000
        self.state = "ready"
        self.log(f"ready (warm-up {self.warmup_ms:.0f} ms)")
        self.ready.set()

    def read_stderr(self):
        for line in self.proc.stderr:
            line = line.rstrip()
            if line.startswith("host: rustnn backend "):
                self.device = line.removeprefix("host: rustnn backend ")
            self.stderr_tail = (self.stderr_tail + [line])[-5:]

    def fail(self, message: str):
        self.state = "failed"
        self.error = "\n".join([message] + self.stderr_tail)
        self.log("FAILED: " + self.error.replace("\n", "\n    "))
        self.ready.clear()

    def ask(self, path: str):
        """Sends one image path to the guest and returns its JSON answer, or None if the host died."""
        try:
            self.proc.stdin.write(path + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except (BrokenPipeError, ValueError):
            line = ""
        return json.loads(line) if line else None

    def classify(self, path: str) -> dict:
        if not self.ready.wait(timeout=180):
            return {"error": f"backend {self.label} is not ready ({self.state})"}
        with self.lock:
            answer = self.ask(path)
            if answer is None:
                # A trap in the guest (for example a rustnn error) ends the host process: report it and restart.
                time.sleep(0.2)
                self.fail("the host stopped (trap in the guest?)")
                error = self.error
                threading.Thread(target=self.start, daemon=True).start()
                return {"error": error}
            return answer


class Handler(BaseHTTPRequestHandler):
    backends: dict[str, Backend] = {}

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/":
            self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif route == "/sample.jpg":
            self.send(200, SAMPLE.read_bytes(), "image/jpeg")
        elif route == "/api/status":
            self.send_json(200, {"backends": [backend.info() for backend in self.backends.values()]})
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        backend = self.backends.get(parse_qs(url.query).get("backend", [""])[0])
        length = int(self.headers.get("Content-Length", 0))
        if url.path != "/api/classify" or backend is None:
            return self.send_json(404, {"error": "unknown backend"})
        if not 0 < length <= MAX_UPLOAD:
            return self.send_json(413, {"error": "picture missing or larger than 20 MB"})
        # The guest can only read inside the repository, so the upload is stored there for the duration of the call.
        UPLOADS.mkdir(exist_ok=True)
        upload = UPLOADS / f"{uuid.uuid4().hex}.jpg"
        upload.write_bytes(self.rfile.read(length))
        start = time.perf_counter()
        try:
            answer = backend.classify(guest_path(upload))
        finally:
            upload.unlink(missing_ok=True)
        answer["roundtrip_ms"] = (time.perf_counter() - start) * 1000
        answer["backend"] = backend.info()
        self.send_json(200 if "error" not in answer else 500, answer)

    def send_json(self, status: int, body: dict):
        self.send(status, json.dumps(body).encode(), "application/json")

    def send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # keep the terminal quiet


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trtx", action="store_true", help="also run the TensorRT-RTX host (NVIDIA GPU)")
    args = parser.parse_args()
    backends = [Backend("cpu", "CPU · Burn", ROOT / "host/target/release/host")]
    if args.trtx:
        backends.append(Backend("gpu", "GPU · TensorRT-RTX", ROOT / "host/target/trtx/release/host"))
    Handler.backends = {backend.id: backend for backend in backends}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"==> [demo] Server up: http://localhost:{args.port}  (Ctrl+C to stop). "
          "The backends start in the background; the page shows their state.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for backend in backends:
            if hasattr(backend, "proc"):
                backend.proc.kill()


if __name__ == "__main__":
    main()
