"""Hash the two copied Part 7 source trees, independent of Git or Docker."""
import argparse
import hashlib
import json
from pathlib import Path
import stat

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("infrastructure", "workloads")
# Docker excludes generated Python caches. Other unexpected hidden/private or
# artifact paths must be removed from the source checkout before building.
PRIVATE_NAMES = {"assets", "data", "results", "checkpoints"}


def source_hashes(root=ROOT):
    """Return relative-path/SHA256 pairs for all regular copied source files.

    Do not follow links or hash credential/artifact directories. Ignore only
    generated __pycache__ directories, which the Docker recipe excludes.
    Compare file membership and bytes, not absolute paths or mtimes.
    """
    root = Path(root)
    hashes = {}

    def visit(path):
        mode = path.lstat().st_mode
        name = path.name
        if stat.S_ISLNK(mode):
            raise ValueError(f"Symlink in copied source: {path.relative_to(root)}")
        if name == "__pycache__" and stat.S_ISDIR(mode):
            return
        if name.startswith(".") or name in PRIVATE_NAMES or path.suffix in {".pem", ".key", ".pyc", ".pyo", ".pyd"}:
            raise ValueError(f"Unexpected private/artifact path in copied source: {path.relative_to(root)}")
        if stat.S_ISDIR(mode):
            for child in sorted(path.iterdir()):
                visit(child)
        elif stat.S_ISREG(mode):
            hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            raise ValueError(f"Non-regular path in copied source: {path.relative_to(root)}")

    for relative in SOURCE_DIRS:
        directory = root / relative
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError(f"Expected regular source directory: {relative}")
        visit(directory)
        if not any(name.startswith(relative + "/") for name in hashes):
            raise ValueError(f"Empty copied source directory: {relative}")
    return dict(sorted(hashes.items()))


def main(argv=None):
    """Emit the deterministic source manifest, failing before a receipt on error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(source_hashes(args.root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
