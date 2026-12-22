"""Read markdown notes from a folder. Never writes to it."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 6000  # per note sent to the model; longer notes are cut

# Common key formats, masked before a note leaves the machine. A safety net, not a guarantee.
KEYS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"
    r"|\bsk-[A-Za-z0-9_\-]{16,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\b\d{8,10}:[A-Za-z0-9_\-]{35}(?![A-Za-z0-9_\-])",  # Telegram bot token
    re.S,
)


@dataclass(frozen=True)
class Note:
    path: str  # relative to the folder, with forward slashes
    text: str

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]

    @property
    def safe_text(self) -> str:
        return KEYS.sub("[redacted]", self.text)[:MAX_CHARS]


def read_notes(folder: Path) -> list[Note]:
    """All .md files, sorted. Hidden folders (.obsidian, .trash, .git) and symlinks are skipped."""
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    notes = []
    for path in sorted(folder.rglob("*.md")):
        rel = path.relative_to(folder)
        if path.is_symlink() or not path.is_file() or any(p.startswith(".") for p in rel.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if text.strip():
            notes.append(Note(rel.as_posix(), text))
    return notes
