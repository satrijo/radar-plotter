"""Mirror plotter output to the D drive.

The destination is a WSL DrvFs (9p) mount where a single stat costs about
12 ms and mtime is truncated to whole seconds.  Two consequences drive the
design:

* walking the mirror to decide what to copy costs minutes and can never keep up
  with a two-minute timer, so the decision is made against a local index file
  instead -- steady-state runs touch the mirror only for files that changed;
* comparing mtime at nanosecond resolution never matches across DrvFs, so the
  timestamp comparison is done in whole seconds.

The local index is a cache, not the source of truth: if the mirror is wiped or
remounted empty the index is discarded and rebuilt.
"""

from pathlib import Path
import json
import os
import shutil
import tempfile

SOURCE = Path(os.getenv("OUTPUT_SOURCE", "/home/twl/apps/radar-plotter/output"))
DEST = Path(os.getenv("OUTPUT_MIRROR", "/mnt/d/Radar"))
INDEX = Path(os.getenv("MIRROR_INDEX", "/home/twl/apps/radar-plotter/.mirror-index.json"))
SENTINEL = "latest.json"
EXCLUDED = {".latest.json.lock", ".matplotlib-cache"}


def is_excluded(path):
    return any(
        part in EXCLUDED or part.startswith(".") and part != "."
        for part in path.relative_to(SOURCE).parts
    )


def load_index():
    try:
        data = json.loads(INDEX.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    index = {}
    for key, value in data.items():
        if isinstance(value, list) and len(value) == 2:
            index[key] = (int(value[0]), int(value[1]))
    return index


def save_index(index):
    temporary = INDEX.with_suffix(".tmp")
    temporary.write_text(json.dumps({k: [v[0], v[1]] for k, v in index.items()}))
    os.replace(temporary, INDEX)


def stamp(source):
    s = source.stat()
    return (s.st_size, int(s.st_mtime))


def copy_atomic(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as target, source.open("rb") as source_stream:
            shutil.copyfileobj(source_stream, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        shutil.copystat(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    if not SOURCE.is_dir():
        raise SystemExit(f"source missing: {SOURCE}")
    DEST.mkdir(parents=True, exist_ok=True)

    index = load_index()
    if index and not (DEST / SENTINEL).exists():
        # Mirror wiped or remounted empty: never trust a stale index.
        index = {}

    expected = set()
    pending = []
    for source in sorted(SOURCE.rglob("*")):
        if not source.is_file() or is_excluded(source):
            continue
        relative = source.relative_to(SOURCE)
        key = relative.as_posix()
        expected.add(relative)
        current = stamp(source)
        if index.get(key) == current:
            continue
        pending.append((source, relative, key, current, relative.name == SENTINEL))

    # Manifest last, so a reader never sees it point at files not yet copied.
    pending.sort(key=lambda item: item[4])

    changed = 0
    for source, relative, key, current, _ in pending:
        copy_atomic(source, DEST / relative)
        index[key] = current
        changed += 1

    removed = 0
    for key in [k for k in index if Path(k) not in expected]:
        try:
            (DEST / key).unlink()
            removed += 1
        except OSError:
            pass
        index.pop(key, None)

    save_index(index)
    print(f"source={SOURCE} mirror={DEST} changed={changed} "
          f"removed={removed} files={len(expected)}")


if __name__ == "__main__":
    main()