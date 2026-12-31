"""Private creation for new local SQLite files; never chmod existing files."""

import os
from urllib.parse import parse_qs, unquote, urlsplit


def reserve_database(path):
    """Create a missing SQLite file with owner-only permissions before SQLite opens it.

    SQLite URI read-only, read-write-only and in-memory connections cannot create
    a file. Existing paths are left alone, including their permissions. Archive
    admission remains responsible for validating paths and holding its lease.
    """
    name = os.fsdecode(path)
    if not name or name == ':memory:':
        return
    # SQLite also recognizes file: URIs in builds with URI support enabled by
    # default, even when Python's uri argument is false.
    if name.startswith('file:'):
        parts = urlsplit(name)
        if parts.netloc not in ('', 'localhost'):
            return  # SQLite will reject unsupported URI authorities.
        modes = parse_qs(parts.query, keep_blank_values=True).get('mode', [])
        if modes and modes[-1] != 'rwc':
            return
        name = unquote(parts.path)
        if name == ':memory:' or not name:
            return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(name, flags, 0o600)
    except FileExistsError:
        return
    os.close(fd)
