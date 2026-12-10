"""Fixed EmbeddingGemma 2 text/image/audio space served by an isolated CPU runtime.

Image payloads use the nested content-item format of llama.cpp /v1/embeddings.
Do not substitute /embedding image_data: that endpoint can ignore image bytes.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from .model import ModelUnavailable, _request


DEFAULT_EMBEDDING_URL = "http://127.0.0.1:8098"
MODEL_ID = "google/embeddinggemma-2:Q8_0:2188ac1deca4b77d-c4a8a52691ecef40:768:sentence-similarity-v1"
MODEL_FILENAME = "embeddinggemma-2-Q8_0.gguf"


class EmbeddingUnavailable(ModelUnavailable):
    pass


class LocalEmbedder:
    model_id = MODEL_ID
    dimension = 768
    dimensions = 768

    def __init__(self, url: str | None = None, *, timeout: float = 30.0) -> None:
        self.url = (url or os.environ.get("R10A_EMBED_URL") or DEFAULT_EMBEDDING_URL).rstrip("/")
        parsed = urlparse(self.url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Embeddings are restricted to a local HTTP endpoint")
        self.timeout = timeout
        self._lock = threading.Lock()

    def health(self) -> dict:
        props = _request(self.url + "/props", timeout=min(2, self.timeout))
        model = str(props.get("model_path", "")).replace("\\", "/").split("/")[-1]
        if model != MODEL_FILENAME:
            raise EmbeddingUnavailable(f"Embedding model identity mismatch: expected {MODEL_FILENAME}, got {model}")
        return props

    def encode(self, text: str = "", image=None, audio: bytes | None = None) -> list[float]:
        if not isinstance(text, str) or len(text) > 12000:
            raise ValueError("Embedding text must be a string of at most 12000 characters")
        if not text.strip() and image is None and audio is None:
            raise ValueError("At least one text, image or audio input is required")
        content = []
        if text.strip():
            # Symmetric task prefix is identical for memories and queries. This
            # adapter never learns/modifies the embedding distances from feedback.
            content.append({"type": "text", "text": "task: sentence similarity | query: " + text.strip()})
        if image is not None:
            if isinstance(image, bytes):
                from PIL import Image
                picture = Image.open(io.BytesIO(image)).convert("RGB")
            else:
                picture = image.convert("RGB").copy()
            picture.thumbnail((1280, 1280))
            buffer = io.BytesIO()
            picture.save(buffer, "PNG")
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")}})
        if audio is not None:
            if not isinstance(audio, bytes) or not audio:
                raise ValueError("Audio must be nonempty WAV bytes")
            content.append({"type": "input_audio", "input_audio": {
                "data": base64.b64encode(audio).decode("ascii"), "format": "wav"}})
        with self._lock:
            props = self.health()
            modalities = props.get("modalities", {})
            if image is not None and not modalities.get("vision"):
                raise EmbeddingUnavailable("Embedding server has no image encoder")
            if audio is not None and not modalities.get("audio"):
                raise EmbeddingUnavailable("Embedding server has no audio encoder")
            # The extra {content: ...} is essential. Top-level image_data is
            # silently ignored by the old native endpoint (upstream issue 30082).
            response = _request(self.url + "/v1/embeddings", {
                "model": "embeddinggemma-2", "input": [{"content": content}], "encoding_format": "float"
            }, timeout=self.timeout)
        try:
            vector = response["data"][0]["embedding"]
            if not isinstance(vector, list) or len(vector) != self.dimension:
                raise ValueError(f"Expected {self.dimension} embedding dimensions")
            numbers = [float(value) for value in vector]
            if any(not math.isfinite(value) for value in numbers):
                raise ValueError("Embedding contained NaN or infinity")
            norm = math.sqrt(sum(value * value for value in numbers))
            if norm < 1e-12:
                raise ValueError("Embedding has zero length")
            return [value / norm for value in numbers]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise EmbeddingUnavailable(f"Invalid embedding response: {exc}") from exc


def background_threads(cpu_count: int | None = None) -> int:
    """CPU threads for embedding beside the person's own work: half the
    processors, at most four, so a 4-vCPU office PC keeps two free."""
    count = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    return max(1, min(4, int(count) // 2))


class EmbeddingServer:
    """An owned CPU-only child; no global runtime/Python/GPU changes.

    ``background`` starts it below normal priority, without busy-wait polling,
    so the person's applications (and remote-control tools) are served first.
    """
    def __init__(self, directory: str | Path, *, port: int = 8098,
                 manifest: str | Path | None = None, threads: int | None = None,
                 background: bool = False) -> None:
        if not 1024 <= port <= 65535:
            raise ValueError("Invalid embedding server port")
        self.directory = Path(directory)
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.manifest = Path(manifest) if manifest else Path(__file__).resolve().parents[2] / "tools" / "runtime" / "embedding-manifest.json"
        self.threads = max(1, int(threads)) if threads else min(8, os.cpu_count() or 4)
        self.background = bool(background)
        self.process = None
        self._log = None

    def start(self, timeout: float = 90.0) -> dict:
        # Reachable incompatible endpoints must never be replaced.
        try:
            props = _request(self.url + "/props", timeout=1)
        except ModelUnavailable:
            props = None
        if props is not None:
            LocalEmbedder(self.url).health()
            return {"url": self.url, "owned": self.process is not None, "props": props}
        if not self.manifest.is_file():
            raise EmbeddingUnavailable("Embedding runtime is not installed. Run python tools/setup_embedding.py")
        assets = json.loads(self.manifest.read_text(encoding="utf-8"))
        for name in ("executable", "model", "mmproj"):
            if not Path(assets.get(name, "")).is_file():
                raise EmbeddingUnavailable(f"Embedding {name} file is missing; rerun tools/setup_embedding.py")
        command = [assets["executable"], "-m", assets["model"], "--mmproj", assets["mmproj"],
                   "--embedding", "--pooling", "mean", "--embd-normalize", "2", "-ngl", "0",
                   "-c", "4096", "-b", "4096", "-ub", "4096", "-t", str(self.threads),
                   "--host", "127.0.0.1", "--port", str(self.port)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if self.background:
            # Low thread priority and no spinning between work items; the
            # process class below normal keeps it behind interactive programs.
            command += ["--prio", "-1", "--poll", "0"]
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._log = (self.directory / "embedding-server.log").open("ab")
        try:
            self.process = subprocess.Popen(command, stdout=self._log, stderr=self._log,
                                            creationflags=flags)
            (self.directory / "embedding-server.json").write_text(json.dumps({
                "pid": self.process.pid, "url": self.url, "model_id": MODEL_ID, "command": command}, indent=2), encoding="utf-8")
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise EmbeddingUnavailable(f"Embedding child exited; inspect {self.directory / 'embedding-server.log'}")
                try:
                    props = LocalEmbedder(self.url).health()
                    return {"url": self.url, "owned": True, "props": props}
                except ModelUnavailable:
                    time.sleep(0.25)
            raise EmbeddingUnavailable("Embedding child startup timed out")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
        if self._log is not None:
            self._log.close()
            self._log = None
