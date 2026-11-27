"""Download directed-weighted (or temporal) sources used by this paper."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RAW.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) academic-research-fetch"}

SOURCES = {
    "fao_trade": {
        "urls": [
            "https://networks.skewed.de/net/fao_trade/files/fao_trade.csv.zip",
            "https://networks.skewed.de/net/fao_trade/files/fao_trade.gml.zip",
            "https://manliodedomenico.com/data/FAO_Multiplex_Trade.zip",
        ],
        "kind": "zip",
    },
    "email_eu_temporal": {
        "urls": [
            "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
        ],
        "kind": "gz",
        "filename": "email-Eu-core-temporal.txt",
    },
    "bitcoin_otc": {
        "urls": [
            "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
        ],
        "kind": "gz",
        "filename": "soc-sign-bitcoinotc.csv",
    },
}


def fetch(url: str) -> bytes:
    req = Request(url, headers=UA)
    with urlopen(req, timeout=180) as resp:
        return resp.read()


def looks_like_zip(blob: bytes) -> bool:
    return len(blob) >= 4 and blob[:2] == b"PK"


def looks_like_gzip(blob: bytes) -> bool:
    return len(blob) >= 2 and blob[:2] == b"\x1f\x8b"


def save_zip(blob: bytes, dest: Path) -> list[Path]:
    if not looks_like_zip(blob):
        preview = blob[:200].decode("utf-8", errors="replace")
        raise ValueError(f"not a zip file; preview={preview!r}")
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            target = dest / Path(name).name
            target.write_bytes(zf.read(name))
            written.append(target)
    return written


def save_gz(blob: bytes, dest: Path, filename: str) -> Path:
    if not looks_like_gzip(blob):
        preview = blob[:200].decode("utf-8", errors="replace")
        raise ValueError(f"not a gzip file; preview={preview!r}")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / filename
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as gz:
        target.write_bytes(gz.read())
    return target


def download_one(key: str) -> bool:
    spec = SOURCES[key]
    dest = RAW / key
    print(f"==> {key}")
    last_err = None
    for url in spec["urls"]:
        print(f"    try {url}")
        try:
            blob = fetch(url)
            print(f"    bytes={len(blob)}")
            dest.mkdir(parents=True, exist_ok=True)
            if spec["kind"] == "zip":
                files = save_zip(blob, dest)
                for f in files:
                    print(f"    saved {f.name} ({f.stat().st_size} bytes)")
            else:
                f = save_gz(blob, dest, spec["filename"])
                print(f"    saved {f.name} ({f.stat().st_size} bytes)")
            return True
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"    FAIL: {exc}")
    print(f"    skipped {key}: {last_err}")
    return False


def main() -> None:
    ok = []
    for key in SOURCES:
        if download_one(key):
            ok.append(key)
    print("\nDownloaded:", ", ".join(ok) if ok else "(none)")
    print("Synthetic-DW is generated locally by build_multiplex.py and does not need a download.")


if __name__ == "__main__":
    main()
