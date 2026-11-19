"""Explicitly download or verify the pinned pretrained files; standard library only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Download missing files from official sources")
    mode.add_argument("--check", action="store_true", help="Verify files without downloading")
    args = parser.parse_args()
    assets = json.loads((ROOT / "configs/model_assets.json").read_text(encoding="utf-8"))
    missing = []
    for asset in assets:
        target = ROOT / asset["path"]
        if not target.exists():
            if not args.download:
                missing.append(asset["path"])
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # An exclusive temporary file avoids altering any existing checkpoint.
            temporary = target.with_name(target.name + ".download")
            print("Downloading", asset["path"], flush=True)
            with temporary.open("xb") as destination:
                request = urllib.request.Request(asset["url"], headers={"User-Agent": "IACV-Assignment1"})
                with urllib.request.urlopen(request, timeout=120) as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        destination.write(block)
            if sha256(temporary) != asset["sha256"]:
                raise SystemExit(f"Hash mismatch; not installed: {temporary}")
            if target.exists():
                raise SystemExit(f"Target appeared while downloading; not replaced: {target}")
            os.rename(temporary, target)
        if sha256(target) != asset["sha256"]:
            raise SystemExit(f"Hash mismatch; existing file was not replaced: {target}")
        print("OK", asset["path"])
    if missing:
        raise SystemExit("Missing files (run with --download):\n" + "\n".join(missing))
    print("All pinned pretrained files verified.")


if __name__ == "__main__":
    main()
