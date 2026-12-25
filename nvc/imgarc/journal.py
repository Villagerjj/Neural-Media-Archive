"""The name table (spec 5): one append-only text journal per writing machine, lines '<tag> <json>', tags chained by SHA-256."""
import hashlib, json, os, socket, time
from . import fence
from .fence import Refused
KNOWN = {"hello", "tool", "obj", "put", "rm", "mv", "cond", "keep", "drop", "void"}
ZERO = "0" * 16


def machine(uuid):
    """12 hex for this machine in the archive with this uuid (2); with uuid "" the machine alone (names the self-test result of 15.2)."""
    m = os.environ.get("IMGARC_MACHINE")
    if m:
        return m
    try:
        mid = open("/etc/machine-id").read().strip()
    except OSError:
        mid = socket.gethostname()
    return hashlib.sha256(b"imgarc-machine\n" + mid.encode() + b"\n" + uuid.encode()).hexdigest()[:12]


def tag(prev, js):
    return hashlib.sha256(prev.encode() + js).hexdigest()[:16]


def check_path(p):
    """5.2: a legal archive path, or Refused."""
    if not isinstance(p, str) or not p or "\0" in p or any(x in ("", ".", "..") for x in p.split("/")):
        raise Refused("illegal archive path %r" % (p,))
    return p


def folder(p):
    return p.rpartition("/")[0]


class Journal:
    def __init__(self, root, uuid, mid):
        self.dir = os.path.join(root, "journal"); self.uuid, self.mid = uuid, mid; self.file = os.path.join(self.dir, mid + ".nvj")
        self.hfile = os.path.join(root, "local", "head." + mid)      # "<s> <tag>" of the last record this machine wrote (machine-local)
        self.fd = None; self.hfd = None; self.last = ZERO; self.s = 0; self.n = 0; self.problems = []; self.torn = None; self.files = []

    def head(self):
        """(s, tag) of the last record this machine appended, as noted in local/, or None when there is no note."""
        try:
            s, t = fence.read(self.hfile).split()
            return int(s), t.decode("ascii")
        except (OSError, ValueError):
            return None

    def load(self):
        """-> [(n, machine, s, record)] in fold order. Fills problems (damage elsewhere than the own torn tail) and torn (offset to cut at)."""
        out = []; self.problems = []; self.torn = None; hd = self.head(); at = None
        self.files = sorted(f for f in (os.listdir(self.dir) if os.path.isdir(self.dir) else []) if f.endswith(".nvj"))
        for fn in self.files:
            mid = fn[:-4]; own = mid == self.mid; data = fence.read(os.path.join(self.dir, fn)); lines = data.split(b"\n"); prev = ZERO; off = 0; first = True
            for i, l in enumerate(lines):
                last = i >= len(lines) - 2 and not any(lines[i + 1:])
                if i == len(lines) - 1:
                    if l:
                        if own: self.torn = off
                        else: self.problems.append("%s line %d: no newline at the end" % (fn, i + 1))
                    break
                ok = len(l) > 17 and l[16:17] == b" " and tag(prev, l[17:]) == l[:16].decode("ascii", "replace"); rec = None
                if ok:
                    try:
                        rec = json.loads(l[17:]); ok = isinstance(rec, dict) and "t" in rec and "s" in rec and "n" in rec
                    except ValueError:
                        ok = False
                if not ok:
                    if own and last:
                        self.torn = off; break
                    self.problems.append("%s line %d: wrong tag or unreadable record" % (fn, i + 1))
                else:
                    if first and (rec["t"] != "hello" or rec.get("arc") != self.uuid or rec.get("mid") != mid):
                        self.problems.append("%s line 1: not the hello record of this archive and machine" % fn)
                    first = False; out.append((rec["n"], mid, rec["s"], rec))
                    if own:
                        self.last = l[:16].decode(); self.s = max(self.s, rec["s"])
                        if hd and rec["s"] == hd[0]: at = self.last
                    self.n = max(self.n, rec["n"])
                prev = l[:16].decode("ascii", "replace"); off += len(l) + 1
            if first and data and not (own and self.torn == 0):
                self.problems.append("%s: no hello record" % fn)
        if hd and (self.s < hd[0] or at != hd[1]):          # 5.7: the journal ends before the last record this machine wrote, or holds another one there
            self.problems.append("%s.nvj reaches record %d, but this machine wrote up to record %d: lines were lost, damaged or replaced by an older copy "
                                 "(nothing is cut or collected; if the older journal is meant, delete local/head.%s)" % (self.mid, self.s, hd[0], self.mid)); self.torn = None
        out.sort(key=lambda x: x[:3])
        return out

    def append(self, t, **f):
        if self.fd is None:
            fence.mkdir(self.dir); self.fd = fence.open_append(self.file); fence.mkdir(os.path.dirname(self.hfile)); self.hfd = fence.open_rw(self.hfile)
        rec = dict(s=self.s + 1, n=self.n + 1, ts=int(time.time()), t=t, **f)
        js = json.dumps(rec, separators=(",", ":"), ensure_ascii=True).encode("ascii"); tg = tag(self.last, js)
        fence.append(self.fd, tg.encode() + b" " + js + b"\n")
        self.last = tg; self.s += 1; self.n += 1
        fence.write_at(self.hfd, b"%016d %s\n" % (self.s, tg.encode()))          # after the line is durable, so the note is never ahead of it
        return rec

    def close(self):
        if self.fd is not None:
            os.fsync(self.hfd); os.close(self.hfd); os.close(self.fd); self.fd = self.hfd = None
