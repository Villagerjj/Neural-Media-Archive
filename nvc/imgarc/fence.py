"""The write fence (spec 14.2) and the error types. Every write, append, rename, unlink, truncate and mkdir of the package goes
through this module, which first resolves the target and refuses anything outside the allowed roots (the archive, a get target,
a --cache directory) or inside the Vault / ~/Sync. Sources are opened read-only through read_source()."""
import fcntl, os
from pathlib import Path


class ImgArcError(Exception):
    pass


class NotFound(ImgArcError):
    def __init__(self, path):
        self.path = path; super().__init__("no such name: %r" % (path,))


class Missing(ImgArcError):
    def __init__(self, kind, oid, rep, path=None):
        self.kind, self.oid, self.rep, self.path = kind, oid, rep, path
        super().__init__("object file is not here: kind %s %s.%s%s" % (kind, oid, rep, "" if path is None else ", needed by %r" % (path,)))


class Damaged(ImgArcError):
    def __init__(self, kind, oid, rep, stage, path=None, why=""):
        self.kind, self.oid, self.rep, self.stage, self.path = kind, oid, rep, stage, path
        super().__init__("damaged object (%s): kind %s %s.%s%s%s" % (stage, kind, oid, rep, "" if path is None else ", needed by %r" % (path,), ": " + why if why else ""))


class Refused(ImgArcError):
    def __init__(self, reason):
        self.reason = reason; super().__init__(reason)


_roots = []; _ops = 0
frozen = False           # set for a dry run (-n) of a command that needs no cache: every write is refused loudly


def _parts(p):
    return [x for x in os.path.realpath(p).split(os.sep) if x]


def inside(p, root):
    a, b = _parts(p), _parts(root)
    return a[:len(b)] == b


def vault():
    from nvc import config
    return str(config.VAULT)


def sync():
    return os.path.join(os.path.expanduser("~"), "Sync")


def forbidden(p, around=True):
    """Name of the protected tree that p lies in (or, with around, contains); None if p is fine."""
    for bad, what in ((vault(), "the Vault"), (sync(), "~/Sync")):
        if inside(p, bad) or (around and inside(bad, p)):
            return what
    try:
        from nvc import config
        config.assert_not_synced(Path(p))
    except RuntimeError:
        return "~/Sync"
    return None


def allow(p, what="archive root", sources=()):
    """Checks 14.1 a / b and registers p as a root that may be written. Returns the resolved path."""
    rp = os.path.realpath(p); bad = forbidden(rp)
    if bad:
        raise Refused("%s %s lies in or around %s" % (what, rp, bad))
    for s in sources:
        if inside(rp, s) or inside(s, rp):
            raise Refused("%s %s contains or lies inside the source tree %s" % (what, rp, os.path.realpath(s)))
    if rp not in _roots:
        _roots.append(rp)
    return rp


def _gate(target):
    global _ops
    target = os.fspath(target)
    rp = os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(target))), os.path.basename(target))
    if frozen:
        raise Refused("dry run (-n): a write was attempted and refused: %s" % rp)
    if forbidden(rp, False) or not any(inside(rp, r) for r in _roots):
        raise Refused("write outside the allowed roots refused: %s" % rp)
    tick()
    return rp


def tick():
    global _ops
    _ops += 1
    if os.environ.get("IMGARC_TEST") == "1" and os.environ.get("IMGARC_CRASH_AT") == str(_ops):
        os._exit(9)


def mkdir(p):
    if not os.path.isdir(p):
        _gate(p); os.makedirs(p, exist_ok=True)


def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_file(p, data, sync=True):
    """data: one buffer, or a tuple of buffers written one after the other (no joined copy)."""
    _gate(p); fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        for part in data if isinstance(data, tuple) else (data,):
            mv = memoryview(part).cast("B"); o = 0
            while o < len(mv):
                o += os.write(fd, mv[o:o + (1 << 26)])
        if sync:
            os.fsync(fd)
    finally:
        os.close(fd)


def replace(a, b, sync=True):
    _gate(a); _gate(b); os.replace(a, b)
    if sync:
        fsync_dir(os.path.dirname(b))


def unlink(p):
    _gate(p); os.unlink(p)


def rmdir(p):
    _gate(p); os.rmdir(p)


def truncate(p, n):
    _gate(p); os.truncate(p, n)


def utime(p, ns):
    _gate(p); os.utime(p, ns=(ns, ns))


def open_append(p):
    _gate(p)
    return os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)


def open_rw(p):
    _gate(p)
    return os.open(p, os.O_RDWR | os.O_CREAT, 0o644)


def write_at(fd, data):
    """A small fixed record rewritten in place at offset 0 (the journal head of 5.7); not fsynced here."""
    tick(); os.pwrite(fd, data, 0)


def append(fd, line):
    """One os.write on an O_APPEND descriptor, fsynced before returning."""
    tick()
    if os.write(fd, line) != len(line):
        raise ImgArcError("short write to the journal")
    os.fsync(fd)


def lock(p):
    _gate(p); fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd); raise Refused("another process is writing to this archive (lock held)")
    return fd


def read_source(p):
    """A source file, read-only. Returns (bytes, stat before, stat after). Asked for in one piece (its size and one byte more),
    so that a file is not held twice while its pieces are joined."""
    fd = os.open(p, os.O_RDONLY)
    try:
        st = os.fstat(fd); out = []; n = 0
        while True:
            b = os.read(fd, max(1 << 20, min(1 << 30, st.st_size + 1 - n)))
            if not b:
                break
            out.append(b); n += len(b)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return (out[0] if len(out) == 1 else b"".join(out)), st, os.fstat(fd)
    finally:
        os.close(fd)


def read_head(p, n=16):
    """The first bytes of a source file, read-only."""
    fd = os.open(p, os.O_RDONLY)
    try:
        return os.read(fd, n)
    finally:
        os.close(fd)


def read(p):
    with open(p, "rb") as f:
        return f.read()


def read_split(p, n):
    """(first n bytes, the rest) of a file, each read into its own object (unbuffered: the rest is read into one buffer of its size)."""
    with open(p, "rb", buffering=0) as f:
        return f.read(n), f.readall()


def read_at(p, offset, n):
    with open(p, "rb") as f:
        f.seek(offset)
        return f.read(n)
