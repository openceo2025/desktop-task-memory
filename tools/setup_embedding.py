"""Install pinned official llama.cpp + EmbeddingGemma 2 assets inside this project.

No pip, shared PATH/settings updates or modifications to the reference R10 runtime.
All downloads are public files and must match official SHA256/LFS object hashes.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "tools" / "runtime"
RELEASE = "b11483"
EMBEDDING_REVISION = "58faf90940886df2d62be555c8765d00dac362c5"
EMBEDDING_SOURCE = f"https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/{EMBEDDING_REVISION}"
ASSETS = [
    ("llama-b11483-bin-win-cpu-x64.zip",
     "https://github.com/ggml-org/llama.cpp/releases/download/b11483/llama-b11483-bin-win-cpu-x64.zip",
     "539e25b409997b262eb2c71b6c3a4857acf4f2c2d72dc3ca7a84a80636b6f71b"),
    ("embeddinggemma-2-Q8_0.gguf",
     f"{EMBEDDING_SOURCE}/embeddinggemma-2-Q8_0.gguf",
     "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"),
    ("mmproj-embeddinggemma-2-Q8_0.gguf",
     f"{EMBEDDING_SOURCE}/mmproj-embeddinggemma-2-Q8_0.gguf",
     "c4a8a52691ecef40618438928bdf9e68379b854e24166f292592353db0aab64f"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(asset) -> dict:
    filename, url, expected = asset
    destination = (RUNTIME / filename).resolve()
    if not destination.is_relative_to(RUNTIME.resolve()):
        raise ValueError("Download path escaped isolated runtime")
    if destination.is_file() and sha256(destination) == expected:
        print(f"Verified existing {filename}", flush=True)
        return {"path": str(destination), "url": url, "sha256": expected}
    partial = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "Desktop-Task-Memory-local-setup/1.0"})
    digest = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as handle:
        while block := response.read(4 * 1024 * 1024):
            handle.write(block)
            digest.update(block)
            total += len(block)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"SHA256 mismatch for {filename}; .partial was retained and will not execute")
    partial.replace(destination)
    print(f"Downloaded and SHA256 verified {filename}: {total} bytes", flush=True)
    return {"path": str(destination), "url": url, "sha256": expected, "bytes": total}


def setup() -> dict:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(download, ASSETS))
    binary_dir = RUNTIME / RELEASE
    binary_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(RUNTIME / ASSETS[0][0]) as archive:
        for member in archive.infolist():
            resolved = (binary_dir / member.filename).resolve()
            if not resolved.is_relative_to(binary_dir.resolve()):
                raise RuntimeError("Unsafe archive member path")
        for member in archive.infolist():
            destination=binary_dir/member.filename
            if member.is_dir():
                destination.mkdir(parents=True,exist_ok=True)
                continue
            # A matching DLL may be in use by an existing local embedder. Do
            # not rewrite it just to rebase the manifest to the current PC.
            if destination.is_file():
                with archive.open(member) as source:
                    expected=hashlib.sha256(source.read()).hexdigest()
                if sha256(destination)==expected:continue
            archive.extract(member,binary_dir)
    servers = list(binary_dir.rglob("llama-server.exe"))
    if len(servers) != 1:
        raise RuntimeError("Expected one isolated llama-server executable")
    manifest = {"release": RELEASE, "source": "official ggml-org binary and GGUF repository",
                "executable": str(servers[0]), "model": str(RUNTIME / ASSETS[1][0]),
                "mmproj": str(RUNTIME / ASSETS[2][0]), "assets": results}
    (RUNTIME / "embedding-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(setup(), indent=2))
