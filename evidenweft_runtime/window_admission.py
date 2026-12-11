"""Opt-in, process-owned D5 budget leases on one shared local Linux filesystem."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4


def _check_private(fd, expected_type):
    info = os.fstat(fd)
    if (stat.S_IFMT(info.st_mode) != expected_type or info.st_uid != os.geteuid()
            or info.st_mode & 0o077):
        raise ValueError("D5 admission needs private owner-only storage")


@contextmanager
def _open_checked(name, kind, flags, *, parent=None):
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                 0o600, dir_fd=parent)
    try:
        _check_private(fd, kind)
        yield fd
    finally:
        os.close(fd)


def _reserved_bytes(directory, flock, exclusive):
    reserved = 0
    for name in os.listdir(directory):
        if not name.startswith("lease-"):
            continue
        with _open_checked(name, stat.S_IFREG, os.O_RDONLY, parent=directory) as fd:
            try:
                flock(fd, exclusive)
            except BlockingIOError:
                data = os.read(fd, 64).strip()
                if not data.isdigit() or len(data) >= 64 or int(data) <= 0:
                    raise ValueError("Invalid active D5 budget")
                reserved += int(data)
            else:
                # The descriptor lock is already released by the former owner.
                # The arbitration lock prevents a second scanner or writer here.
                os.unlink(name, dir_fd=directory)
    return reserved


def _try_lease(root, required, headroom):
    from fcntl import flock, LOCK_EX, LOCK_NB

    # Use the visible hierarchy root so sibling groups with a common ancestor
    # contend too. Every participant has to use the same private local root.
    scope = Path("/sys/fs/cgroup").stat()
    domain = f"cgroup-v2-{scope.st_dev}-{scope.st_ino}"
    directory_flags = os.O_DIRECTORY | os.O_RDONLY
    exclusive = LOCK_EX | LOCK_NB
    with _open_checked(root, stat.S_IFDIR, directory_flags) as parent:
        try:
            os.mkdir(domain, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
        with _open_checked(domain, stat.S_IFDIR, directory_flags, parent=parent) as directory:
            with _open_checked("admission.lock", stat.S_IFREG, os.O_CREAT | os.O_RDWR,
                               parent=directory) as arbiter:
                flock(arbiter, exclusive)
                reserved = _reserved_bytes(directory, flock, exclusive)
                available = headroom()
                if available is None or required + reserved > available:
                    return None
                name = f"lease-{uuid4().hex}"
                fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC,
                             0o600, dir_fd=directory)
                try:
                    flock(fd, exclusive)
                    data = str(required).encode("ascii")
                    if os.write(fd, data) != len(data):
                        raise OSError("Short D5 lease write")
                except BaseException:
                    os.close(fd)
                    raise
                return fd


@contextmanager
def d5_parallel_admission(required, headroom):
    """Admit optional overlap immediately or let the requested work run serially."""
    directory = os.environ.get("EVIDENWEFT_D5_ADMISSION_DIR")
    if required is None or sys.platform != "linux" or not directory or not Path(directory).is_absolute():
        yield False
        return
    try:
        lease = _try_lease(directory, required, headroom)
    except (OSError, ValueError):
        lease = None
    try:
        yield lease is not None
    finally:
        if lease is not None:
            os.close(lease)
