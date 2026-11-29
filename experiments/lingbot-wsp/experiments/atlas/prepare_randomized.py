#!/usr/bin/env python3
"""Install the complete official RoboTwin unseen texture split used in randomized evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile


REVISION = "981caecb31217ba118ceecacf6862efba036dc6c"
URL = f"https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/{REVISION}/background_texture.zip"
ARCHIVE_BYTES = 10_970_687_027
UNSEEN_START = 9_959_841_288
CENTRAL_START = 10_969_484_758
CENTRAL_BYTES = 1_202_171
CENTRAL_SHA = "3eee3b52cddf6af519562b39de86de70d4d9f6378ceb607eba682082a989cc87"
MANIFEST_SHA = "d0cb9a288805bc35346d00ca8425020a8689c6d6df7e235d843ba167e499519b"
PREFIX = "background_texture/unseen/"
EXPECTED = {f"{i}.png" for i in range(1000)}


def download_range(target, start, stop):
    size = stop - start + 1
    for attempt in range(1, 4):
        request = Request(URL, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=45) as response:
                if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{ARCHIVE_BYTES}"):
                    raise RuntimeError("The official provider did not serve the pinned HTTP byte interval")
                target.seek(start)
                remaining = size
                while remaining:
                    block = response.read(min(4 * 1024 * 1024, remaining))
                    if not block:
                        raise OSError("Truncated texture interval")
                    target.write(block)
                    remaining -= len(block)
            return
        except (HTTPError, URLError, OSError) as error:
            if attempt == 3:
                raise RuntimeError(f"Official texture download failed ({type(error).__name__})") from None
            time.sleep(2 ** attempt)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_existing(destination, receipt):
    if not receipt.is_file():
        raise FileExistsError("Existing unseen texture directory needs a verified official receipt")
    data = json.loads(receipt.read_text())
    if data["central_sha256"] != CENTRAL_SHA or data["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Existing pooled textures have a different source manifest")
    actual = {path.name for path in destination.iterdir()}
    if actual != EXPECTED or set(data["files"]) != EXPECTED:
        raise ValueError("Existing official texture split has missing or additional names")
    for name, meta in data["files"].items():
        path = destination / name
        if path.stat().st_size != meta["bytes"] or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Existing official texture differs: {name}")


def prepare(robotwin, receipt):
    destination = robotwin / "assets/background_texture/unseen"
    temp_receipt = receipt.with_suffix(".part")
    if destination.exists():
        existing_receipt = receipt if receipt.is_file() else temp_receipt
        verify_existing(destination, existing_receipt)
        if existing_receipt == temp_receipt:
            temp_receipt.replace(receipt)
        print("Official unseen texture split verified", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wsp-randomized-", dir=destination.parent) as directory:
        temporary = Path(directory)
        archive_path = temporary / "texture-split.zip"
        with archive_path.open("w+b") as archive:
            archive.truncate(ARCHIVE_BYTES)
            download_range(archive, CENTRAL_START, ARCHIVE_BYTES - 1)
            archive.seek(CENTRAL_START)
            if hashlib.sha256(archive.read(CENTRAL_BYTES)).hexdigest() != CENTRAL_SHA:
                raise ValueError("Official ZIP64 central directory checksum differs")
            interval = 64 * 1024 * 1024
            for start in range(UNSEEN_START, CENTRAL_START, interval):
                end = min(start + interval, CENTRAL_START) - 1
                download_range(archive, start, end)
                print("texture split bytes", end - UNSEEN_START + 1, "/", CENTRAL_START - UNSEEN_START, flush=True)
        stage = temporary / "unseen"
        stage.mkdir()
        files = {}
        with zipfile.ZipFile(archive_path) as payload:
            infos = {entry.filename.removeprefix(PREFIX): entry for entry in payload.infolist()
                     if entry.filename.startswith(PREFIX) and not entry.is_dir()}
            manifest = "\n".join(f"{name} {entry.file_size} {entry.CRC:08x}" for name, entry in sorted(infos.items()))
            if set(infos) != EXPECTED or hashlib.sha256(manifest.encode()).hexdigest() != MANIFEST_SHA:
                raise ValueError("Official unseen texture member catalogue differs")
            for name, info in sorted(infos.items()):
                if not UNSEEN_START <= info.header_offset < CENTRAL_START:
                    raise ValueError(f"Texture outside the verified ZIP range: {name}")
                data = payload.read(info)
                if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) != info.file_size:
                    raise ValueError(f"Invalid pinned PNG texture: {name}")
                (stage / name).write_bytes(data)
                files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "crc32": f"{info.CRC:08x}"}
        temp_receipt.write_text(json.dumps({"source": URL, "revision": REVISION, "archive_bytes": ARCHIVE_BYTES,
                                            "verification": "Pinned ZIP64 directory SHA-256 and all unseen member CRCs",
                                            "central_sha256": CENTRAL_SHA, "manifest_sha256": MANIFEST_SHA,
                                            "count": len(files), "files": files}, indent=2) + "\n")
        stage.rename(destination)
        temp_receipt.replace(receipt)
        print("Installed and verified", len(files), "official unseen textures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.robotwin_root.resolve(), args.receipt.resolve())
