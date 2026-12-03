"""Download the fitted states used in the paper from its versioned GitHub release."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/Sonder528/submarine-das-phase-picker/releases/download/v1.0.0"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(filename, entry):
    target = ROOT / entry["path"]
    if target.is_file() and checksum(target) == entry["sha256"]:
        print(f"Verified {entry['path']}")
        return
    if target.exists():
        raise ValueError(f"{target} already exists with different contents. Move it aside before downloading.")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(f"{RELEASE}/{filename}", headers={"User-Agent": "submarine-das-phase-picker"})
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if temporary.stat().st_size != entry["bytes"] or checksum(temporary) != entry["sha256"]:
            raise ValueError(f"Integrity check failed for {filename}. Retry the download.")
        os.replace(temporary, target)
        print(f"Downloaded and verified {entry['path']}")
    finally:
        temporary.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("historical", "development", "all"), nargs="?", default="historical")
    group = cli.parse_args().group
    entries = json.loads((ROOT / "weights.json").read_text())
    for name, entry in entries.items():
        subset = "historical" if name == "aligned_state.pt" else "development"
        if group in ("all", subset):
            download(name, entry)


if __name__ == "__main__":
    main()
