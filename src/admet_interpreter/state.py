"""Durable per-run cache and row results, serialized by an advisory run lock."""
import errno
import fcntl
import hashlib
import json
import os
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path

from .common import canonical_json

LOCK_ROOT_ENV = "ADMET_INTERPRETER_LOCK_ROOT"
DEFAULT_LOCK_ROOT = "/tmp"


def _lock_name(resource):
    resource = Path(resource)
    # Resolve directory aliases, but do not follow a legacy lock-file symlink.
    identity = resource.parent.resolve() / resource.name
    return hashlib.sha256(os.fsencode(identity)).hexdigest() + ".lock"


@contextmanager
def _private_lock_directory(lock_root):
    root = Path(lock_root if lock_root is not None else os.environ.get(LOCK_ROOT_ENV, DEFAULT_LOCK_ROOT))
    if not root.is_absolute():
        raise ValueError(f"{LOCK_ROOT_ENV} must be an absolute path to a local filesystem")
    root = root.resolve(strict=True)
    uid = os.geteuid()
    directory_name = f"admet-interpreter-locks-{uid}"
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    root_fd = os.open(root, directory_flags)
    try:
        info = os.fstat(root_fd)
        # Shared writable roots such as /tmp must protect their entries with
        # the sticky bit. A private, user-owned root is also supported.
        if info.st_uid not in (0, uid) or (
            info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX
        ):
            raise PermissionError(f"Insecure lock root: {root}")
        try:
            os.mkdir(directory_name, mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        directory_fd = os.open(directory_name, directory_flags, dir_fd=root_fd)
        try:
            info = os.fstat(directory_fd)
            if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
                raise PermissionError(f"Lock directory must be owned by UID {uid} with mode 0700: {root / directory_name}")
            yield directory_fd, root / directory_name
        finally:
            os.close(directory_fd)
    finally:
        os.close(root_fd)


@contextmanager
def run_lock(path, *, lock_root=None):
    """Lock a stable resource identity using node-local storage.

    The logical path still identifies the run or pilot output root. No lock
    file is opened on that filesystem. All cooperating processes on the
    same node and UID must use the same local lock root.
    """
    filename = _lock_name(path)
    with _private_lock_directory(lock_root) as (directory_fd, directory):
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(filename, flags, 0o600, dir_fd=directory_fd)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
                raise PermissionError(f"Insecure lock file: {directory / filename}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise RuntimeError(f"Run is already active: {path}") from None
                if exc.errno == errno.ENOLCK:
                    raise OSError(
                        errno.ENOLCK,
                        f"Local filesystem cannot provide flock; set {LOCK_ROOT_ENV} "
                        "to a shared-by-this-user, node-local lock root (e.g. /tmp)",
                        str(directory / filename),
                    ) from exc
                raise
            yield
        finally:
            # Closing the descriptor releases flock. Keep the inode in place
            # so that another process cannot acquire a different lock file.
            os.close(fd)


class State:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS rows (row_id TEXT PRIMARY KEY, detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT NOT NULL);
        """)

    def get_row(self, row_id):
        row = self.connection.execute("SELECT detail FROM rows WHERE row_id=?", (row_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_get(self, key):
        row = self.connection.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_put(self, key, response):
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (key, canonical_json(response)))

    def save(self, row_id, detail):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO rows VALUES (?,?)", (row_id, canonical_json(detail)))

    def iter_rows(self):
        for (detail,) in self.connection.execute("SELECT detail FROM rows ORDER BY row_id"):
            yield json.loads(detail)

    def close(self):
        self.connection.close()
