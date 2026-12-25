"""File classes of an archive (the owner's sync-order roles, 2026-10-20) and the mtime stamp that makes Syncthing's
"oldest first" pull order follow them. Names inside the archive are hashes and fixed words, so the order can only be
steered by modification time. Journals are never stamped: they are appended to, stay newest, and so arrive last, which
means a name shows up on another device only after the files it needs.

  provider    an object file that another stored object is built on (a base picture, later the shared models)
  cargo       per-folder adapters (LoRAs) under models/; none exist yet
  standalone  an object file nothing else needs and that needs nothing
  leecher     an object file built on another one (depth > 0)
  link        a second name for content already stored: a journal record only, no file of its own"""
import collections, os
from nvc.imgarc import Archive

ORDER = ("provider", "cargo", "standalone", "leecher")
STAMP = {c: 946684800 + 86400 * i for i, c in enumerate(ORDER)}  # 2000-01-01, -02, -03, -04 (UTC)


def classify(a):
    """-> ({(kind, oid, rep): class} for every present object file, number of link names)."""
    present = {k: e["rec"] for k, e in a.reps.items() if e["st"] in ("present", "cond")}
    bases = {(1, r["b"], r["br"]) for r in present.values() if r.get("d", 0) > 0 and r.get("b")}
    cls = {}
    for k, r in present.items():
        cls[k] = "provider" if k in bases else "leecher" if r.get("d", 0) > 0 else "standalone"
    seen = collections.Counter((p["o"], p["r"]) for p in a.names.values())
    return cls, sum(n - 1 for n in seen.values())


def report(a):
    cls, links = classify(a); n = collections.Counter(); b = collections.Counter()
    for k, c in cls.items():
        n[c] += 1; b[c] += present_size(a, k)
    lines = ["%-10s %7d files %10.1f MB" % (c, n[c], b[c] / 1e6) for c in ORDER]
    lines.append("%-10s %7d names (journal records, no files)" % ("link", links))
    return "\n".join(lines)


def present_size(a, k):
    return a.reps[k]["rec"].get("sz", 0)


def stamp(a, dry=False):
    """Set every present object file's mtime to its class's stamp. -> number of files changed."""
    cls, _ = classify(a); done = 0
    for (kind, o, r), c in cls.items():
        f = a._file(o, r); t = STAMP[c]
        try:
            if int(os.stat(f).st_mtime) != t:
                if not dry: os.utime(f, (t, t))
                done += 1
        except OSError:
            pass
    return done
