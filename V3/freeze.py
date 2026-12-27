"""Verify the source identity of the vendored physics and optional V2.8 checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDORED = ("config.py", "disturbances.py", "instrumentation.py", "leach_plant.py")


def git_blob(path: Path) -> str:
    # Windows checkouts may replace LF with CRLF. Compare the canonical text.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def check(*, legacy: bool = False, root: Path = HERE.parent) -> dict:
    reference = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))
    blobs = reference["blobs"]
    targets = {HERE / "_baseline" / name: blobs["envs/leach_sim/" + name]
               for name in VENDORED}
    if legacy:
        targets.update({root / path: blob for path, blob in blobs.items()})
    errors = [str(path) for path, expected in targets.items()
              if not path.is_file() or git_blob(path) != expected]
    if errors:
        raise RuntimeError("Missing or changed baseline files: " + ", ".join(errors))
    return {"revision": reference["revision"], "vendored_files": len(VENDORED),
            "legacy_files": len(blobs) if legacy else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="Also check the original repository tree")
    print(json.dumps(check(legacy=parser.parse_args().legacy), indent=2))
