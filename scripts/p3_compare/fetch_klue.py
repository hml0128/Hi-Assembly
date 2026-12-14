"""Fetch only the pinned public tokenizer and safetensors file. No user input."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from urllib.request import urlopen, Request

REVISION = "02f94ba5e3fcb7e2a58a390b8639b0fac974a8da"
BASE = f"https://huggingface.co/klue/roberta-base/resolve/{REVISION}/"
FOLDER = Path(__file__).resolve().parents[2] / "dataset/models/klue-roberta-base"
HASHES = {
    "config.json": "71E0B0EA43D6B05C1A92484E0DEB8A71B471F7787C3A7C97FC664E62347A08F5",
    "special_tokens_map.json": "2B2B6960DB46DFC77BE309404710B41541FB8F46596B9622F5456BE4538DF942",
    "tokenizer_config.json": "2C869369E1420125B87876B036EF9715E6844E73DCABB65791E0F655AA11CB9D",
    "tokenizer.json": "66AC6204E18A45FA724FCA7D44BC5F450881AA4C34F6352DDF27ADA2294F07D3",
    "vocab.txt": "1AD4978B5DBE269DCC402A3C6EB71CEAB21D712BCA3B7D3B9994845E54CDCB39",
    "model.safetensors": "0833ea5b78f6d45cc713d097ebd8206d30c892ddbb46ae6c6122aae2efcb7c59",
}
SIZE = 442635012
BLOCK = 2**21


def valid(path, expected):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected.lower()


def fetch_block(start):
    end = min(start + BLOCK, SIZE) - 1
    req = Request(BASE + "model.safetensors?download=true",
                  headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=50) as f:
                if f.status != 206 or f.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("Bad byte range")
                chunk = f.read()
                if len(chunk) != end - start + 1:
                    raise OSError("Missing bytes")
                return chunk
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        dst = FOLDER / name
        if valid(dst, expected):
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        if name == "model.safetensors":
            if not tmp.exists() and dst.exists() and dst.stat().st_size < SIZE:
                dst.replace(tmp)
            start = tmp.stat().st_size if tmp.exists() else 0
            if start >= SIZE:
                raise ValueError("Existing partial file has a bad digest")
            with tmp.open("ab") as out, ThreadPoolExecutor(8) as pool:
                for i, chunk in enumerate(pool.map(fetch_block, range(start, SIZE, BLOCK))):
                    out.write(chunk)
                    if i % 16 == 0:
                        print(out.tell(), "/", SIZE, flush=True)
        else:
            with urlopen(BASE + name, timeout=45) as f:
                tmp.write_bytes(f.read())
        if not valid(tmp, expected):
            raise ValueError("SHA256 mismatch for " + name)
        tmp.replace(dst)
        print(name, "verified", flush=True)


if __name__ == "__main__":
    fetch()
