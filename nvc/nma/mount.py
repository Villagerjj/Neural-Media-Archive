"""Read-write FUSE view of an NMA archive (imgarc + .nms3 audio + .nvbv video + writable overlay).

Base compressed stores (imgarc, audio/map, video/map) remain untouched and immutable.
Any edits, uploads, renames, or deletions are stored cleanly inside the encrypted archive root under:
  <root>/overlay/files/<relpath>                    (newly added or copy-on-write edited files/dirs)
  <root>/overlay/tombstones/<sha256(relpath)>.del   (UTF-8 JSON {"path": rel, "ts": ns} hiding base entries)

This overlay format is 100% conflict-free for Syncthing/rsync and shared identically across:
  - Linux (nvc/nma/mount.py)
  - SteamOS / Steam Deck (NMA-Portable/app/nma_mount_lite.py)
  - Android (DroidFS ArchiveVolume.kt)
"""
import errno
import hashlib
import json
import os
import shutil
import stat
import threading
import time
import mfusepy
from nvc.imgarc import Archive, ImgArcError, NotFound, Missing, Damaged
from nvc.nma import audio, hifi_audio, video

RELOAD = 5.0
OVERLAY_DIR = "overlay"
OVERLAY_FILES = os.path.join(OVERLAY_DIR, "files")
OVERLAY_TOMBS = os.path.join(OVERLAY_DIR, "tombstones")


def jsig(root):
    d = os.path.join(root, "journal")
    try:
        return tuple(sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(d)))
    except OSError:
        return ()


def _tomb_name(rel: str) -> str:
    return hashlib.sha256(rel.encode("utf-8")).hexdigest() + ".del"


class View(mfusepy.Operations):
    use_ns = True

    def __init__(self, root, log=None, cache=None):
        self.root, self.log, self._mu = os.path.realpath(root), log, threading.Lock()
        self.ov_files = os.path.join(self.root, OVERLAY_FILES)
        self.ov_tombs = os.path.join(self.root, OVERLAY_TOMBS)
        self.au = audio.Store(self.root, cache); self.asig = None
        self.nms = hifi_audio.AudioNmsStore(self.root, cache); self.nsig = None
        self.vid = video.VideoStore(self.root, cache); self.vsig = None
        self.a = None; self.sig = None; self.checked = 0.0; self.t0 = time.time_ns()
        self._open_fds = {}   # fh -> dict(kind="ov"|"base", fd=int|None, path=str)
        self._next_fh = 1
        self._reload(force=True)

    def _reload(self, force=False):
        now = time.monotonic()
        if not force and now - self.checked < RELOAD:
            return
        self.checked = now
        s = jsig(self.root); s2 = self.au.sig(); s3 = self.vid.sig(); s4 = self.nms.sig()
        if s == self.sig and s2 == self.asig and s3 == self.vsig and s4 == self.nsig and self.a is not None:
            return
        a = Archive(self.root, cache_mb=512, mem_mb=4000)
        if self.a is not None:
            self.a.close()
        self.au.load(); self.asig = s2
        self.vid.load(); self.vsig = s3
        self.nms.load(); self.nsig = s4
        d = dict(a.dirs())
        for p in set(self.au.maps) | set(self.vid.maps) | set(self.nms.maps):
            if p in a.names:
                continue
            i = p.find("/")
            while i >= 0:
                d[p[:i]] = d.get(p[:i], 0) + 1
                i = p.find("/", i + 1)
        self.a, self.sig, self._dirs = a, s, d
        if self.log:
            self.log("archive (re)opened: %d names%s" % (len(a.names), "; " + "; ".join(a.notes) if a.notes else ""))

    def _p(self, path):
        # Preserve literal backslashes on POSIX (only '/' is a path separator!)
        parts = [seg for seg in path.split("/") if seg and seg != "."]
        if any(seg == ".." for seg in parts):
            raise mfusepy.FuseOSError(errno.EACCES)
        return "/".join(parts)

    def _ov_path(self, rel: str) -> str:
        return os.path.join(self.ov_files, rel) if rel else self.ov_files

    def _tomb_path(self, rel: str) -> str:
        return os.path.join(self.ov_tombs, _tomb_name(rel))

    def _is_tombstoned(self, rel: str) -> bool:
        if not rel:
            return False
        if os.path.exists(self._tomb_path(rel)):
            return True
        # Check ancestor dir tombstones (unless resurrected in overlay/files)
        i = rel.find("/")
        while i >= 0:
            if os.path.exists(self._tomb_path(rel[:i])):
                return True
            i = rel.find("/", i + 1)
        return False

    def _write_tombstone(self, rel: str):
        os.makedirs(self.ov_tombs, exist_ok=True)
        tp = self._tomb_path(rel)
        tmp = tp + f".{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"path": rel, "ts": time.time_ns()}, f, separators=(",", ":"))
        os.replace(tmp, tp)

    def _clear_tombstone(self, rel: str):
        tp = self._tomb_path(rel)
        try:
            os.unlink(tp)
        except FileNotFoundError:
            pass

    def _exists_in_base_file(self, rel: str) -> bool:
        return (
            rel in self.vid.maps
            or rel in self.nms.maps
            or rel in self.au.maps
            or self.a.exists(rel)
        )

    def _exists_in_base_dir(self, rel: str) -> bool:
        return rel == "" or rel in self._dirs

    def _read_base_all(self, rel: str) -> bytes:
        """Read the full decoded content of a base archive file (caller holds self._mu)."""
        if rel in self.vid.maps and rel not in self.a.names:
            sz = self.vid.stat(rel)["size"]
            return self.vid.read(rel, 0, sz)
        if rel in self.nms.maps and rel not in self.a.names:
            sz = self.nms.stat(rel)["size"]
            # Read in chunks until EOF in case materialized size differs slightly from estimate
            out = bytearray(); off = 0
            while True:
                chunk = self.nms.read(rel, off, 4 << 20)
                if not chunk:
                    break
                out.extend(chunk); off += len(chunk)
            return bytes(out)
        if rel in self.au.maps and rel not in self.a.names:
            sz = self.au.stat(rel)["size"]
            return self.au.read(rel, 0, sz)
        return self.a.read(rel, 0, None)

    def _cow_to_overlay(self, rel: str, truncate: bool = False) -> str:
        """Ensure rel exists as a writable file in overlay/files/<rel> (caller holds self._mu)."""
        ovp = self._ov_path(rel)
        os.makedirs(os.path.dirname(ovp), exist_ok=True)
        self._clear_tombstone(rel)
        if os.path.isfile(ovp):
            if truncate:
                with open(ovp, "wb"):
                    pass
            return ovp
        if truncate or not self._exists_in_base_file(rel):
            with open(ovp, "wb"):
                pass
            return ovp
        data = self._read_base_all(rel)
        tmp = ovp + f".{os.getpid()}.{threading.get_ident()}.cowtmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, ovp)
        return ovp

    def _err(self, e, path):
        if isinstance(e, NotFound):
            return mfusepy.FuseOSError(errno.ENOENT)
        if self.log:
            self.log("%s: %s" % (path, e))
        return mfusepy.FuseOSError(errno.EIO)

    def getattr(self, path, fh=None):
        p = self._p(path)
        with self._mu:
            self._reload()
            if p == "":
                return dict(st_mode=stat.S_IFDIR | 0o755, st_nlink=2, st_size=0, st_mtime=self.t0, st_ctime=self.t0, st_atime=self.t0)
            ovp = self._ov_path(p)
            if os.path.lexists(ovp):
                st = os.lstat(ovp)
                mode = (stat.S_IFDIR | 0o755) if stat.S_ISDIR(st.st_mode) else (stat.S_IFREG | 0o644)
                return dict(
                    st_mode=mode, st_nlink=st.st_nlink, st_size=st.st_size,
                    st_mtime=st.st_mtime_ns, st_ctime=st.st_ctime_ns, st_atime=st.st_atime_ns,
                    st_blocks=st.st_blocks,
                )
            if self._is_tombstoned(p):
                raise mfusepy.FuseOSError(errno.ENOENT)
            if p in self._dirs:
                return dict(st_mode=stat.S_IFDIR | 0o755, st_nlink=2, st_size=0, st_mtime=self.t0, st_ctime=self.t0, st_atime=self.t0)
            try:
                if p in self.vid.maps and p not in self.a.names:
                    s = self.vid.stat(p)
                elif p in self.nms.maps and p not in self.a.names:
                    s = self.nms.stat(p)
                elif p in self.au.maps and p not in self.a.names:
                    s = self.au.stat(p)
                else:
                    s = self.a.stat(p)
            except ImgArcError as e:
                raise self._err(e, p)
        mt = s["mtime_ns"] or self.t0
        mode = (s["mode"] or 0o644) | 0o644
        return dict(
            st_mode=stat.S_IFREG | (mode & 0o755), st_nlink=1, st_size=s["size"],
            st_mtime=mt, st_ctime=mt, st_atime=mt,
            st_blocks=(s["stored_bytes"] + 511) // 512,
        )

    def _list_merged_dir(self, p: str):
        """Return sorted list of visible child names in directory p (caller holds self._mu)."""
        names = set()
        ovp = self._ov_path(p)
        ov_is_dir = os.path.isdir(ovp)
        base_is_dir = (p == "" or (p in self._dirs and not self._is_tombstoned(p)))
        if not ov_is_dir and not base_is_dir:
            raise mfusepy.FuseOSError(errno.ENOENT)

        if base_is_dir:
            pre = p + "/" if p else ""
            for q in set(self.au.maps) | set(self.vid.maps) | set(self.nms.maps):
                if q.startswith(pre):
                    child = q[len(pre):].partition("/")[0]
                    child_rel = f"{p}/{child}" if p else child
                    if not self._is_tombstoned(child_rel):
                        names.add(child)
            try:
                for n, _ in self.a.listdir(p):
                    child_rel = f"{p}/{n}" if p else n
                    if not self._is_tombstoned(child_rel):
                        names.add(n)
            except NotFound:
                pass
            except ImgArcError as e:
                raise self._err(e, p)

        if ov_is_dir:
            try:
                for ent in os.scandir(ovp):
                    if not ent.name.endswith(".cowtmp"):
                        names.add(ent.name)
            except OSError:
                pass
        return sorted(names)

    def readdir(self, path, fh):
        p = self._p(path)
        with self._mu:
            self._reload()
            return [".", ".."] + self._list_merged_dir(p)

    def access(self, path, amode):
        self.getattr(path)
        return 0

    def open(self, path, flags):
        p = self._p(path)
        is_write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC | os.O_CREAT))
        with self._mu:
            self._reload()
            ovp = self._ov_path(p)
            if is_write:
                if os.path.isdir(ovp):
                    raise mfusepy.FuseOSError(errno.EISDIR)
                if not os.path.isfile(ovp):
                    if self._is_tombstoned(p) or not self._exists_in_base_file(p):
                        if not (flags & os.O_CREAT):
                            raise mfusepy.FuseOSError(errno.ENOENT)
                    ovp = self._cow_to_overlay(p, truncate=bool(flags & os.O_TRUNC))
                os_flags = (flags & ~os.O_CREAT)
                if not (os_flags & (os.O_WRONLY | os.O_RDWR)):
                    os_flags |= os.O_RDWR
                fd = os.open(ovp, os_flags, 0o644)
                fh = self._next_fh; self._next_fh += 1
                self._open_fds[fh] = dict(kind="ov", fd=fd, path=p)
                return fh

            # Read-only open
            if os.path.isfile(ovp):
                fd = os.open(ovp, os.O_RDONLY)
                fh = self._next_fh; self._next_fh += 1
                self._open_fds[fh] = dict(kind="ov", fd=fd, path=p)
                return fh
            if self._is_tombstoned(p) or not self._exists_in_base_file(p):
                raise mfusepy.FuseOSError(errno.ENOENT)
            fh = self._next_fh; self._next_fh += 1
            self._open_fds[fh] = dict(kind="base", fd=None, path=p)
            return fh

    def create(self, path, mode, fi=None):
        p = self._p(path)
        with self._mu:
            self._reload()
            ovp = self._ov_path(p)
            os.makedirs(os.path.dirname(ovp), exist_ok=True)
            self._clear_tombstone(p)
            fd = os.open(ovp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            fh = self._next_fh; self._next_fh += 1
            self._open_fds[fh] = dict(kind="ov", fd=fd, path=p)
            return fh

    def read(self, path, size, offset, fh):
        p = self._p(path)
        with self._mu:
            ent = self._open_fds.get(fh)
            if ent is not None and ent["kind"] == "ov":
                return os.pread(ent["fd"], size, offset)
            # Support direct View.read() callers with fh=0 too
            ovp = self._ov_path(p)
            if os.path.isfile(ovp):
                with open(ovp, "rb") as f:
                    f.seek(offset)
                    return f.read(size)
            if self._is_tombstoned(p):
                raise mfusepy.FuseOSError(errno.ENOENT)
            if p in self.vid.maps and p not in self.a.names:
                try:
                    return self.vid.read(p, offset, size)
                except (OSError, RuntimeError, KeyError) as e:
                    if self.log: self.log("%s: %s" % (p, e))
                    raise mfusepy.FuseOSError(errno.EIO)
            if p in self.nms.maps and p not in self.a.names:
                try:
                    return self.nms.read(p, offset, size)
                except (OSError, RuntimeError, KeyError) as e:
                    if self.log: self.log("%s: %s" % (p, e))
                    raise mfusepy.FuseOSError(errno.EIO)
            if p in self.au.maps and p not in self.a.names:
                try:
                    return self.au.read(p, offset, size)
                except (OSError, RuntimeError, KeyError) as e:
                    if self.log: self.log("%s: %s" % (p, e))
                    raise mfusepy.FuseOSError(errno.EIO)
            try:
                return self.a.read(p, offset, size)
            except ImgArcError as e:
                raise self._err(e, p)

    def write(self, path, data, offset, fh):
        with self._mu:
            ent = self._open_fds.get(fh)
            if ent is None or ent["kind"] != "ov":
                raise mfusepy.FuseOSError(errno.EBADF)
            return os.pwrite(ent["fd"], data, offset)

    def truncate(self, path, length, fh=None):
        p = self._p(path)
        with self._mu:
            self._reload()
            if fh is not None and fh in self._open_fds and self._open_fds[fh]["kind"] == "ov":
                os.ftruncate(self._open_fds[fh]["fd"], length)
                return 0
            ovp = self._cow_to_overlay(p, truncate=(length == 0))
            os.truncate(ovp, length)
            return 0

    def flush(self, path, fh):
        with self._mu:
            ent = self._open_fds.get(fh)
            if ent and ent["kind"] == "ov" and ent["fd"] is not None:
                try:
                    os.fsync(ent["fd"])
                except OSError as e:
                    raise mfusepy.FuseOSError(e.errno or errno.EIO)
        return 0

    def fsync(self, path, datasync, fh):
        return self.flush(path, fh)

    def release(self, path, fh):
        with self._mu:
            ent = self._open_fds.pop(fh, None)
            if ent and ent["kind"] == "ov" and ent["fd"] is not None:
                os.close(ent["fd"])
        return 0

    def unlink(self, path):
        p = self._p(path)
        with self._mu:
            self._reload()
            ovp = self._ov_path(p)
            existed_ov = os.path.lexists(ovp)
            if existed_ov:
                if os.path.isdir(ovp):
                    raise mfusepy.FuseOSError(errno.EISDIR)
                os.unlink(ovp)
            existed_base = self._exists_in_base_file(p) and not self._is_tombstoned(p)
            if existed_base:
                self._write_tombstone(p)
            if not existed_ov and not existed_base:
                raise mfusepy.FuseOSError(errno.ENOENT)
        return 0

    def mkdir(self, path, mode):
        p = self._p(path)
        with self._mu:
            self._reload()
            ovp = self._ov_path(p)
            if os.path.exists(ovp) or (self._exists_in_base_dir(p) and not self._is_tombstoned(p)):
                raise mfusepy.FuseOSError(errno.EEXIST)
            os.makedirs(ovp, exist_ok=True)
            self._clear_tombstone(p)
        return 0

    def rmdir(self, path):
        p = self._p(path)
        if not p:
            raise mfusepy.FuseOSError(errno.EBUSY)
        with self._mu:
            self._reload()
            children = self._list_merged_dir(p)
            if children:
                raise mfusepy.FuseOSError(errno.ENOTEMPTY)
            ovp = self._ov_path(p)
            if os.path.isdir(ovp):
                os.rmdir(ovp)
            if self._exists_in_base_dir(p):
                self._write_tombstone(p)
        return 0

    def rename(self, old, new):
        p_old = self._p(old)
        p_new = self._p(new)
        if p_old == p_new:
            return 0
        with self._mu:
            self._reload()
            ov_old = self._ov_path(p_old)
            ov_new = self._ov_path(p_new)
            # Determine whether old is file or dir
            if os.path.isdir(ov_old) or (not os.path.lexists(ov_old) and p_old in self._dirs and not self._is_tombstoned(p_old)):
                # Directory rename: move overlay tree and migrate any base children into overlay
                os.makedirs(ov_new, exist_ok=True)
                self._clear_tombstone(p_new)
                if os.path.isdir(ov_old):
                    for r, ds, fs in os.walk(ov_old):
                        rel_sub = os.path.relpath(r, ov_old)
                        dst_dir = ov_new if rel_sub == "." else os.path.join(ov_new, rel_sub)
                        os.makedirs(dst_dir, exist_ok=True)
                        for fn in fs:
                            os.replace(os.path.join(r, fn), os.path.join(dst_dir, fn))
                    shutil.rmtree(ov_old, ignore_errors=True)
                # Copy any remaining visible base files under p_old/ into p_new/
                pre = p_old + "/"
                base_files = [
                    q for q in (set(self.a.names) | set(self.au.maps) | set(self.vid.maps) | set(self.nms.maps))
                    if q.startswith(pre) and not self._is_tombstoned(q)
                ]
                for q in base_files:
                    dst_rel = p_new + "/" + q[len(pre):]
                    dst_ov = self._ov_path(dst_rel)
                    if not os.path.exists(dst_ov):
                        os.makedirs(os.path.dirname(dst_ov), exist_ok=True)
                        with open(dst_ov, "wb") as f:
                            f.write(self._read_base_all(q))
                    self._clear_tombstone(dst_rel)
                    self._write_tombstone(q)
                if self._exists_in_base_dir(p_old):
                    self._write_tombstone(p_old)
                return 0

            # File rename (supports POSIX atomic replace, e.g. editor .tmp -> target.m3u!)
            if not os.path.isfile(ov_old):
                if self._is_tombstoned(p_old) or not self._exists_in_base_file(p_old):
                    raise mfusepy.FuseOSError(errno.ENOENT)
                ov_old = self._cow_to_overlay(p_old, truncate=False)
            os.makedirs(os.path.dirname(ov_new), exist_ok=True)
            self._clear_tombstone(p_new)
            os.replace(ov_old, ov_new)
            if self._exists_in_base_file(p_old):
                self._write_tombstone(p_old)
        return 0

    def utimens(self, path, times=None):
        p = self._p(path)
        with self._mu:
            ovp = self._ov_path(p)
            if os.path.exists(ovp):
                os.utime(ovp, ns=times)
        return 0

    def chmod(self, path, mode):
        return 0

    def chown(self, path, uid, gid):
        return 0

    def statfs(self, path):
        v = os.statvfs(self.root)
        return {k: getattr(v, k) for k in ("f_bsize", "f_frsize", "f_blocks", "f_bfree", "f_bavail", "f_files", "f_ffree", "f_favail", "f_namemax")}

    def destroy(self, path):
        with self._mu:
            for ent in self._open_fds.values():
                if ent["kind"] == "ov" and ent["fd"] is not None:
                    try:
                        os.close(ent["fd"])
                    except OSError:
                        pass
            self._open_fds.clear()
        if self.a is not None:
            self.a.close()


def mount(root, mountpoint, foreground=True, log=None, cache=None):
    mfusepy.FUSE(
        View(root, log, cache), mountpoint,
        foreground=foreground, ro=False, nothreads=False,
        fsname="nma", subtype="nma",
        attr_timeout=0, entry_timeout=0,
    )
