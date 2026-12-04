"""Download the 11 BIRD dev SQLite databases (the Mini-Dev databases) if missing.

The Mini-Dev questions ship in ``data/minidev.json`` (BIRD, CC BY-SA 4.0). The
databases are the BIRD dev databases, fetched from the BIRD maintainers'
official mirror (``dev.zip`` -> nested ``dev_databases.zip``) and checked
against the SHA-256 of the files the reference run used.

    python -m ao_lite.fetch_data [--dest ao_lite/data/bird_dev]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEV_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
DEFAULT_DEST = Path(__file__).resolve().parent / "data" / "bird_dev"

SHA256 = {
    "california_schools": "986817d793479801ed55133e55aa27e335422c0cd3866b54a3d6317b7c5f09c1",
    "card_games": "c98bdb57fe7474da798b407785544b9af0daaad5d61fd21e2a73309493bc1227",
    "codebase_community": "92101be6d2a9f6adceea59d38f6d1c556087f9eea1432432a21268cb1348036d",
    "debit_card_specializing": "b3d149ad05746dbbe5116e229e17e18f09c39db43cf117d9ef3441753608b691",
    "european_football_2": "e4d361dbeec6591a4b315877c0c481da05c8ff5a3d389b34d6e17b6f15bee4e0",
    "financial": "d15d89cdb068a202b6f2b99342af44dffc1d52545b39ceaf62efdc0ba570101e",
    "formula_1": "17185981cd747f6cdc374cb02a6096db3130e6ec2ddc582fe1686a28fb4c4c8a",
    "student_club": "eb89bcfe97eefa386a27904ec5aa15159811a7eac894ec659a36e48fa9f76b77",
    "superhero": "75e94a2c3236ee3bb2c01fb97a1c4b4c1c269bcefd4eab1d04be323d2d0825b1",
    "thrombosis_prediction": "e7e16d74b4731b4b8d33fdbe8c29cd5622620788ce8d1f335631f65fc7cf1db9",
    "toxicology": "f5fa7f21af1ad878ff8fef1b0582b8cb2d7ed63dbac65ff16d2ba05667650c5b",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing(dest: Path) -> list[str]:
    return [db for db in SHA256 if not (dest / db / f"{db}.sqlite").exists()]


def verify(dest: Path) -> dict[str, bool]:
    return {db: _sha256(dest / db / f"{db}.sqlite") == h for db, h in SHA256.items()}


def ensure_databases(dest: Path = DEFAULT_DEST, url: str = DEV_ZIP_URL) -> Path:
    dest = Path(dest)
    if not missing(dest):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BIRD dev databases from {url} ...", file=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dev.zip"
        with urllib.request.urlopen(url) as resp, open(archive, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        with zipfile.ZipFile(archive) as outer:
            inner_name = next(n for n in outer.namelist() if n.endswith("dev_databases.zip"))
            inner_bytes = outer.read(inner_name)
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            for name in inner.namelist():
                p = Path(name)
                if p.suffix != ".sqlite" or p.stem not in SHA256 or "__MACOSX" in p.parts:
                    continue
                target = dest / p.stem / f"{p.stem}.sqlite"
                target.parent.mkdir(parents=True, exist_ok=True)
                with inner.open(name) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
    still = missing(dest)
    if still:
        raise RuntimeError(f"databases missing after download: {still}")
    bad = [db for db, ok in verify(dest).items() if not ok]
    if bad:
        print(
            f"WARNING: SHA-256 differs from the reference run's databases for {bad}",
            file=sys.stderr,
        )
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--url", default=DEV_ZIP_URL)
    ap.add_argument("--verify", action="store_true", help="only check SHA-256 of an existing copy")
    args = ap.parse_args()
    if args.verify:
        for db, ok in verify(args.dest).items():
            print(f"{db:28s} {'ok' if ok else 'MISMATCH'}")
        return 0
    ensure_databases(args.dest, args.url)
    print(f"databases ready in {args.dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
