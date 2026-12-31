"""Tell whether the running server matches the code on the disk.

The server loads its code only when it starts. It computes the version then, and the
page computes it again from the files, so a difference means the server is old.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def code_version():
    """Return a short text that changes when any of the server's code files changes."""
    files = [*ROOT.glob("app/*.py"), *ROOT.glob("db/*.py")]
    digest = hashlib.sha256()
    for file in sorted(files):
        if file.name not in ("ui.py", "page.py"):    # the page, not part of the server
            digest.update(file.name.encode() + file.read_bytes())
    return digest.hexdigest()[:12]
