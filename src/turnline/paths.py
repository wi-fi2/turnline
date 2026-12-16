"""Where downloaded models and datasets live. Nothing here is committed."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(os.environ.get("TURNLINE_HOME", Path.cwd() / "data"))
MODELS = ROOT / "models"


def _ipv4() -> dict:
    return {"local_address": "0.0.0.0"} if os.environ.get("TURNLINE_IPV4") == "1" else {}


def http_client(**kw):
    """An httpx client. TURNLINE_IPV4=1 binds to IPv4, for networks where IPv6 routes hang."""
    import httpx

    return httpx.Client(transport=httpx.HTTPTransport(**_ipv4()), **kw)


def async_http_client(**kw):
    import httpx

    return httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(**_ipv4()), **kw)


def fetch(url: str, name: str, sha256: str | None = None) -> Path:
    """Download `url` to the model cache once and verify its checksum when one is given."""
    MODELS.mkdir(parents=True, exist_ok=True)
    dest = MODELS / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        with http_client(timeout=120) as client, client.stream("GET", url, follow_redirects=True) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        tmp.rename(dest)
    if sha256:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"{name}: checksum {digest} does not match the pinned {sha256}")
    return dest


WHISPER_REVISIONS = {
    "tiny": "d90ca5fe260221311c53c58e660288d3deb8d356",
    "base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
}


def whisper_dir(size: str) -> Path:
    """A pinned faster-whisper (CTranslate2) checkpoint from Systran, fetched file by file."""
    rev = WHISPER_REVISIONS[size]
    for f in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        fetch(f"https://huggingface.co/Systran/faster-whisper-{size}/resolve/{rev}/{f}", f"faster-whisper-{size}/{f}")
    return MODELS / f"faster-whisper-{size}"
