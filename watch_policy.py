"""Portable relative-path watch policy (pure function, no filesystem I/O)."""

_EXTS = (".txt", ".md", ".markdown", ".html", ".htm", ".xhtml",
         ".shtml", ".dhtml", ".docx")
_DIRS = frozenset(("__pycache__", "node_modules", "cache", "temp", "tmp",
                   "venv", "build", "dist", "vendor", ".git", ".svn",
                   ".hg", ".idea", ".vscode"))
_WORDS = ("credential", "password", "passwd", "secret", "token", "key",
          "backup", "bak", "private")


def allowed_part(part):
    low = part.casefold()
    return (bool(low) and not low.startswith((".", "~"))
            and low not in _DIRS and not any(w in low for w in _WORDS))


def eligible(relative: str) -> bool:
    """True iff `relative` is a plain, safe, watchable relative path."""
    if not isinstance(relative, str) or not relative.strip():
        return False
    if "\x00" in relative or ":" in relative:
        return False
    if relative.startswith(("/", "\\")) or relative.startswith("~"):
        return False
    parts = [p for p in relative.replace("\\", "/").split("/")
             if p not in ("", ".")]
    if not parts:
        return False
    base = parts[-1].casefold()
    if not base.endswith(_EXTS) or len(base) <= 1:
        return False
    return all(allowed_part(part) for part in parts)
