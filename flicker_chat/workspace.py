"""Filesystem-independent checks for proposed workspace paths and file metadata.

These checks grant no filesystem access. A future adapter must bind the root
and enforce containment at the point of access. A path check followed by an
open, including a no-follow walk of directory descriptors, cannot prevent a
parent from being moved after the last check.
"""

from __future__ import annotations

import os
import stat
import unicodedata


class OutsideWorkspace(ValueError):
    """The candidate must be refused for workspace access."""


class SensitivePath(OutsideWorkspace):
    """The path matched a sensitive-name rule."""


_MAX_PATH_BYTES = 4095
_MAX_COMPONENT_BYTES = 255
_BLOCKED_NAMES = frozenset(
    {
        ".aws",
        ".data",
        ".git",
        ".gnupg",
        ".mozilla",
        ".netrc",
        ".ssh",
        "brave-browser",
        "chromium",
        "firefox profiles",
        "google chrome",
        "microsoft edge",
        "microsoft-edge",
        "safari",
    }
)
_BLOCKED_COMPONENT_PAIRS = frozenset({("firefox", "profiles"), ("microsoft", "edge")})


def relative_path_parts(target: str) -> tuple[str, ...]:
    """Check relative path syntax and sensitive names without filesystem I/O.

    Keep the exact spelling for a future filesystem adapter. Use normalized,
    case-folded spelling only for rejection. A valid spelling says nothing
    about the object behind the name, including symlinks, mounts and aliases.
    """
    if not isinstance(target, str) or not target or len(target) > _MAX_PATH_BYTES:
        raise OutsideWorkspace("expected a nonempty relative workspace path")
    try:
        encoded = target.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise OutsideWorkspace("workspace path must be valid UTF-8") from exc
    if len(encoded) > _MAX_PATH_BYTES:
        raise OutsideWorkspace("workspace path is too long")
    if any(unicodedata.category(char) in {"Cc", "Cf"} for char in target):
        raise OutsideWorkspace("control and format characters are forbidden in workspace paths")

    parts = tuple(target.split("/"))
    if any(len(part) > _MAX_COMPONENT_BYTES for part in encoded.split(b"/")):
        raise OutsideWorkspace("workspace path component is too long")
    previous = ""
    for part in parts:
        folded = unicodedata.normalize("NFKC", part).casefold()
        if (
            folded in {"", ".", ".."}
            or folded.endswith((" ", "."))
            or any(separator in folded for separator in ("/", "\\", ":"))
        ):
            raise OutsideWorkspace("ambiguous or nonrelative workspace path")
        if (
            folded in _BLOCKED_NAMES
            or (previous, folded) in _BLOCKED_COMPONENT_PAIRS
            or folded == ".env"
            or folded.startswith((".env.", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"))
            or folded.endswith((".pem", ".key"))
        ):
            raise SensitivePath("workspace path matches a sensitive name")
        previous = folded
    return parts


def require_single_link_regular_file(info: os.stat_result) -> None:
    """Reject unsafe stat metadata without opening or reading a path.

    A link count is a point-in-time observation. It can detect existing link
    aliases but cannot prove provenance, protect against concurrent changes,
    or establish root containment. The eventual adapter must obtain this
    metadata for the object it will access under its own containment rules.
    """
    if not stat.S_ISREG(info.st_mode):
        raise OutsideWorkspace("workspace content must be a regular file")
    if info.st_nlink != 1:
        raise OutsideWorkspace("workspace content has an unsafe or unknown link count")
