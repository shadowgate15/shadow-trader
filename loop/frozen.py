"""The frozen rules' snapshot: which paths no iteration may touch, and content
hashes of ``tests/frozen/`` and the shared ``data/bars``."""

import hashlib
from pathlib import Path

from loop.sessions import FROZEN_PATHS

TESTS = Path("tests") / "frozen"
BARS = Path("data") / "bars"
# Build output under a hashed tree that running its tests may change.
IGNORED = frozenset({"__pycache__", ".pytest_cache"})


def is_frozen(path: str) -> bool:
    """Whether the repo-relative ``path`` is wholly frozen (see FROZEN_PATHS)."""
    for pattern in FROZEN_PATHS:
        if pattern.endswith("/**"):
            if path.startswith(pattern.removesuffix("**")):
                return True
        elif path == pattern:
            return True
    return False


def tree_hash(root: Path) -> str:
    """SHA-256 over every file under ``root``: its relative path and its bytes.

    A missing ``root`` hashes like an empty one; build output is skipped.
    """
    h = hashlib.sha256()
    files = (
        p
        for p in root.rglob("*")
        if p.is_file() and not IGNORED & set(p.relative_to(root).parts)
    )
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode()
        data = path.read_bytes()
        h.update(f"{len(name)}:{len(data)}:".encode())
        h.update(name)
        h.update(data)
    return h.hexdigest()
