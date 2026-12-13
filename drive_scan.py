"""Drive scanner: yield eligible files as (relative_posix_path, size, mtime_ns)."""
import os
import stat

from watch_policy import allowed_part, eligible

_SKIP_FLAGS = 0x441502  # hidden | temporary | reparse | offline | recall on open/access
_MAX_SIZE = 16777216    # 16 MiB


def unavailable(info):
    return bool(getattr(info, "st_file_attributes", 0) & _SKIP_FLAGS)


def iter_files(root, on_error=lambda: None):
    """Walk root with an os.scandir stack; yield (rel_posix, size, mtime_ns)."""
    root = str(root)
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            on_error()
            continue
        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                on_error()
                continue
            if unavailable(st) or stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                if allowed_part(entry.name):
                    stack.append(entry.path)
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            size = st.st_size
            if not (1 <= size <= _MAX_SIZE):
                continue
            rel = os.path.relpath(entry.path, root).replace(os.sep, '/')
            if eligible(rel):
                yield rel, size, st.st_mtime_ns
