#!/usr/bin/env python
"""imgarc: the lossless image tier of the media archive (specification section 9).
  capped python -W ignore -u scripts/imgarc.py [-a ARCHIVE] [-o key=value]... [--preset NAME] [--json] [-n] [--time-cap S] COMMAND ...
Commands: init pack get ls rm mv verify cmp explain stats config set repack gc selftest.
-n says what would happen and writes nothing: no name, no object, no journal record, no settings, no file of a get. Only pack,
repack and explain still use the cache (coded streams) while they plan, and say so.
Exit codes: 0 done; 1 a mismatch, a damaged or failed file; 2 usage or a refusal; 3 stopped at the time cap, run again."""
import argparse, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nvc.imgarc import Archive, ImgArcError, Refused, NotFound, TimeCap
from nvc.imgarc import fence, png, settings, kat, codec as C
HERE = os.path.dirname(os.path.abspath(__file__))


def mb(n):
    return "%s B" % format(int(n), ",") if n < 1e7 else "%s MB" % format(n / 1e6, ",.1f")


def parser():
    p = argparse.ArgumentParser(prog="imgarc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-a", dest="archive", default=os.environ.get("IMGARC")); p.add_argument("-j", type=int, default=int(os.environ.get("IMG_JOBS", "1")))
    p.add_argument("-o", action="append", default=[], metavar="key=value"); p.add_argument("--preset"); p.add_argument("--json", action="store_true"); p.add_argument("-n", dest="dry", action="store_true")
    p.add_argument("--time-cap", type=float); p.add_argument("--cache-mb", type=int, default=256); p.add_argument("--mem-mb", type=int, default=1200); p.add_argument("--cache")
    p.add_argument("--keep-cache", action="store_true", help="keep the coded trial streams of committed pictures in the archive's cache (larger; a later repack --replan is faster)")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress lines on stderr")
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("init"); c.add_argument("--preset", dest="init_preset", default=None)
    c = s.add_parser("pack"); c.add_argument("src", nargs="*"); c.add_argument("--root"); c.add_argument("--rehash", action="store_true"); c.add_argument("--exclude-from", help="file of archive paths (one per line) to leave out of this pack")
    c.add_argument("--selective-jxl", action="store_true", help="retry low-bitrate whole RGB pictures at effort 9 during pack; keep only smaller verified streams")
    c = s.add_parser("get"); c.add_argument("paths", nargs="+"); c.add_argument("--to", default="."); c.add_argument("--png", default="zlib:6")
    c = s.add_parser("ls"); c.add_argument("path", nargs="?", default=""); c.add_argument("-l", action="store_true"); c.add_argument("-R", action="store_true")
    c = s.add_parser("rm"); c.add_argument("paths", nargs="+"); c.add_argument("-r", action="store_true")
    c = s.add_parser("mv"); c.add_argument("old"); c.add_argument("new"); c.add_argument("--force", action="store_true")
    c = s.add_parser("verify"); c.add_argument("paths", nargs="*"); c.add_argument("--quick", action="store_true"); c.add_argument("--full", action="store_true"); c.add_argument("--against"); c.add_argument("--root")
    c.add_argument("--independent", action="store_true"); c.add_argument("--subset", action="store_true", help="with --against: the archive holds only a part of SRC on purpose; source pictures without a name are not looked for")
    c = s.add_parser("cmp"); c.add_argument("f1"); c.add_argument("f2")
    c = s.add_parser("explain"); c.add_argument("src", nargs="*"); c.add_argument("--root"); c.add_argument("--exact", action="store_true"); c.add_argument("--efforts", action="store_true"); c.add_argument("--repack", action="store_true")
    c.add_argument("--replan", action="store_true"); c.add_argument("--only-required", action="store_true")
    c = s.add_parser("stats"); c.add_argument("path", nargs="?", default=""); c.add_argument("--by", choices=("folder", "form", "depth", "kind")); c.add_argument("--top", type=int, default=5)
    c = s.add_parser("config"); c.add_argument("path", nargs="?"); c.add_argument("--presets", action="store_true"); c.add_argument("--keys", action="store_true")
    c = s.add_parser("set"); c.add_argument("kv", nargs="*"); c.add_argument("--for", dest="pattern"); c.add_argument("--preset", dest="set_preset"); c.add_argument("--unset", action="append", default=[], metavar="KEY")
    c = s.add_parser("repack"); c.add_argument("paths", nargs="*")
    for f in ("--only-required", "--replan", "--free-hidden", "--pixels"): c.add_argument(f, action="store_true")
    c = s.add_parser("gc"); c.add_argument("--grace", type=float); c.add_argument("--cache", dest="gc_cache", action="store_true")
    c = s.add_parser("selftest"); c.add_argument("--writer", action="store_true")
    return p


def overrides(a):
    ov = {}
    if a.preset: ov.update({k: v for k, v in settings.preset(a.preset).items() if k not in settings.ARCHIVE_ONLY})
    for kv in a.o:
        k, v = settings.parse_kv(kv); ov[k] = v
    return ov


def opened(a, write=False, create=False, sources=(), dry=False):
    """dry: nothing is published and no record is written (-n, explain); with write the cache may still be used."""
    if not a.archive:
        raise Refused("no archive given (-a ARCHIVE or $IMGARC); there is no built-in default")
    kw = dict(cache_mb=a.cache_mb, mem_mb=a.mem_mb, jobs=a.j, cache=a.cache, overrides=overrides(a), time_cap=a.time_cap, sources=sources, dry=dry, keep_cache=a.keep_cache)
    if create and (not os.path.exists(a.archive) or (os.path.isdir(a.archive) and not os.listdir(a.archive))):
        arc = Archive.create(a.archive, "balanced", **kw); arc.made = True
    else:
        arc = Archive(a.archive, write=write, **kw); arc.made = False
    arc.selective_jxl = getattr(a, "selective_jxl", False)
    if not (a.json or a.quiet): arc.progress = lambda m: print("  ... " + m, file=sys.stderr, flush=True)
    return arc


def run_note(a, arc, out):
    """8.1: one-shot settings held for this run only; what brings these pictures back to the archive's settings is said key by key."""
    ov = overrides(a)
    if a.j > 1: out.append("-j %d: worker processes are not built yet; this run used one process" % a.j)
    cur = arc.cfg.for_path(None)[0]
    for k, v in ov.items():
        if v != cur[k]:
            out.append("%s with %s=%s for this run; the archive's setting is %s=%s (`imgarc set %s=%s` keeps the run's value). Back to the archive's setting: %s" % (
                a.cmd, k, settings.show(k, v), k, settings.show(k, cur[k]), k, settings.show(k, v), settings.effect(k, v, cur[k])))


def plan_line(t):
    return "%s%s  deepest chain %d  most dependants %d" % ("~" if t.get("est") else " ", mb(t["bytes"]).rjust(14), t.get("deepest", 0), t.get("most_dependants", 0))


def blocks(out, variants):
    for key, rows in variants.items():
        out.append(key); out.extend("  %-10s %s%s" % (r["value"], plan_line(r), "   <- current" if r["current"] else "") for r in rows)


def left_out(R, out):
    out.extend("could not be read, left out: %r (%s)" % pr for pr in R["failed"]); out.extend("source changed while it was read, left out: %r" % p for p in R["changed"])
    out.extend("SOURCE FOLDER COULD NOT BE LISTED, nothing under it was taken: %r (%s)" % pr for pr in R["unlistable"])


def repack_line(a, R, dry):
    return "%s: %d pictures and %d files to re-code (%d names not allowed, %d could be smaller, %d replanned)%s%s; %d names re-pinned, %d check decodes; stored %s -> %s; %s CPU-s" % (
        "repack would" if dry else "repacked", R["plan"]["png"], R["plan"]["files"], R["required"], R["smaller"], R["replanned"], ", %d converted to pixels" % R["plan"]["pixels"] if R["plan"]["pixels"] else "",
        ", %d metadata objects stored again" % R["plan"]["metadata"] if R["plan"]["metadata"] else "", R["files"], R["checked"], mb(R["before"]),
        "%s planned (the re-coded pictures: %s)" % (mb(R["after_plan"]), mb(R["plan_bytes"])) if dry else mb(R.get("after", R["before"])), R["cpu"])


LOOSE = "settings that only ALLOW more (a longer chain, cross_folder = yes, another min_gain, search or band_mp) reach stored pictures with `repack --replan`; png = pixels with `repack --pixels`"


def cmd(a, out):
    c = a.cmd
    if c == "cmp":
        A, B = fence.read_source(a.f1)[0], fence.read_source(a.f2)[0]; same, why = png.same_picture(A, B) if png.sniff(A) == "png" and png.sniff(B) == "png" else (A == B, "compared as bytes")
        out.append("identical (%s)" % why if same else "DIFFERENT: %s" % why); return {"identical": same, "why": why}, 0 if same else 1
    if c == "selftest":
        arc = opened(a, write=not a.dry) if a.archive else None; res = {}; rc = 0
        try:
            for wr in ([False, True] if a.writer else [False]):
                ok, bad = arc.selftest_run(wr, force=True) if arc is not None else kat.writer_test() if wr else kat.reader_test(); name = "writer" if wr else "reader"; res[name] = dict(ok=ok, failures=bad); rc = rc or (0 if ok else 1)
                out.append("selftest %s (%s): %s%s" % (name, C.version_line("cjxl" if wr else "djxl"), "PASS" if ok else "FAIL", "".join("\n  " + b for b in bad)))
        finally:
            if arc is not None: arc.close()
        return res, rc
    if c == "init":
        if not a.archive: raise Refused("no archive given (-a ARCHIVE or $IMGARC)")
        if a.dry:
            out.append("would create %s with\n%s" % (os.path.realpath(a.archive), Archive.create(a.archive, a.init_preset or a.preset or "balanced", check_only=True))); return {"root": os.path.realpath(a.archive), "dry": True}, 0
        arc = Archive.create(a.archive, a.init_preset or a.preset or "balanced"); out.append("created %s\n%s" % (arc.root, arc.cfg.dump())); arc.close(); return {"root": arc.root}, 0
    if c == "config" and (a.presets or a.keys):
        if a.keys:
            out.extend("%-14s %s  (default %s)" % (k, settings.HELP[k], settings.show(k, v)) for k, v in settings.DEFAULTS.items()); return dict(settings.HELP), 0
        for n, pz in settings.PRESETS.items():
            out.append("%-12s %s\n%s%s" % (n, ", ".join("%s=%s" % kv for kv in pz.items()), " " * 13, settings.PRESET_NOTE[n]))
        out.append("all three: dedup yes, png pixels, jpeg jxl, keep_xz yes, other skip, on_write wrap, band_mp 8.5, gc_grace_days 30"); return dict(settings.PRESETS), 0
    if c == "pack":
        src = [os.path.abspath(s) for s in a.src] or [fence.vault()]; arc = opened(a, True, True, src, dry=a.dry)
        try:
            ex = [l.rstrip("\n") for l in open(a.exclude_from, encoding="utf-8", errors="surrogateescape") if l.strip()] if a.exclude_from else ()
            R = arc.pack(src, a.root, rehash=a.rehash, dry=a.dry, exclude=ex)
        finally:
            arc.close()
        bad = len(R["failed"]) + len(R["changed"]) + len(R["unlistable"]); rc = 3 if R.get("stopped") else 1 if bad else 0
        if a.dry:
            out.append("would pack %d names: plan %s" % (R["plan"]["names"], plan_line(R["plan"])) if "plan" in R else "nothing was planned")
            out.append("-n: no name, object or journal record was written; the coded streams of the plan are in the cache%s" % ("; the archive directory did not exist and was created with its settings only" if arc.made else ""))
        else:
            out.append("packed %d files, %s -> %s (%.1f %%): %d whole, %d with a reference (deepest chain %d), %d duplicates; skipped %d other file%s (%s); %d failed; %d check decodes identical; %s CPU-s%s%s" % (
                R["files"], mb(R["src_bytes"]), mb(R["stored"]), 100 * R["stored"] / max(1, R["src_bytes"]), R["whole"], R["ref"], R["deepest"], R["dups"], len(R["skipped"]), "" if len(R["skipped"]) == 1 else "s",
                mb(sum(b for _, b in R["skipped"])), bad, R["checked"], format(R["cpu"], ",.0f"), " (%.2f s/MP for the pictures coded as pixels)" % (R["cpu_png"] / R["mp"]) if R["mp"] else "",
                "; %d unchanged" % R["unchanged"] if R["unchanged"] else "") + ("; %d left out (--exclude-from)" % R["excluded"] if R.get("excluded") else ""))
        out.extend("stored as bytes although it is a PNG: %r (%s)" % pr for pr in R["png_as_bytes"]); out.extend("skipped, not taken: %r (%s)" % (p, mb(b)) for p, b in R["skipped"]); left_out(R, out)
        out.extend("stored whole without a search (over the memory budget): %r" % p for p in R["big"]); out.extend(R.get("notes", []))
        if R["gate_fail"]: out.append("%d streams failed the decode-and-compare gate and were replaced by another form" % R["gate_fail"])
        if R["links"]: out.append("%d symbolic links or special files not taken" % R["links"])
        if R.get("stopped"): out.append("%s: %d of the %d sources of this run are stored (their names are in the archive and stay)" % (R["stopped"], R["files"], R["total"]))
        run_note(a, arc, out); return R, rc
    if c == "explain":
        if a.efforts: out.append("--efforts is not built (see the report); the flag is ignored")
        if a.repack:
            arc = opened(a, True, dry=True)
            try:
                R = arc.repack(a.src or None, only_required=a.only_required, replan=a.replan, explain=True, exact=a.exact)
            finally:
                arc.close()
            out.append(repack_line(a, R, True)); out.extend("cannot be done: %r (%s)" % x for x in R["cannot"][:10]); w = R["what_if"]; t = w["current"]
            out.append("the %d names in scope if they were all planned again (`repack --replan`) under the current settings: %s  forms: %s" % (t["names"], plan_line(t), ", ".join("%s %d" % kv for kv in sorted(t["forms"].items()))))
            out.append("and under one other setting each (`imgarc set KEY=VALUE`, then `repack --replan`):"); blocks(out, w["variants"])
            out.append("sizes marked ~ hold a stream that is neither in the cache nor in the archive (estimate); --exact codes it. %s CPU-s" % R["cpu"]); return R, 0
        src = [os.path.abspath(s) for s in a.src] or [fence.vault()]; arc = opened(a, True, True, src, dry=True)
        try:
            R = arc.explain(src, a.root, exact=a.exact)
        finally:
            arc.close()
        t = R["current"]; out.append("plan under the current settings: %d names, %s of sources -> %s  forms: %s" % (t["names"], mb(t["src"]), plan_line(t), ", ".join("%s %d" % kv for kv in sorted(t["forms"].items()))))
        if R["unchanged"]: out.append("%d sources are already stored and unchanged: they are not planned here, as pack would not touch them; `explain --repack` shows what the settings would do to stored pictures" % R["unchanged"])
        blocks(out, R["variants"]); left_out(R, out)
        if arc.made: out.append("the archive directory did not exist and was created with its settings only (no name, no object)")
        out.append("sizes marked ~ hold a part that was not coded (estimate); --exact codes it. Each row is the planner's own layout for that value, not a proven optimum. Read times and --efforts are not built (see the report). %s CPU-s" % R["cpu"])
        return R, 1 if R["failed"] or R["changed"] or R["unlistable"] else 0
    dry = a.dry and c in ("rm", "mv", "set", "gc", "repack"); W = "would " if dry else ""
    arc = opened(a, write=c == "repack" or (c in ("rm", "mv", "set", "gc") and not dry), dry=dry)
    try:
        if c == "ls":
            names = arc.walk(a.path) if a.R or a.path in arc.names else None; rows = []
            if names is None:
                rows = [(n + ("/" if d else ""), (a.path + "/" if a.path else "") + n, d) for n, d in arc.listdir(a.path)]
            else:
                rows = [(n, n, False) for n in names]
            for shown, full, isdir in rows:
                if a.l and not isdir:
                    st = arc.stat(full); out.append("%12d %10d  %-26s d%-2d %s  %r" % (st["size"], st["stored_bytes"], st["form"], st["depth"], time.strftime("%Y-%m-%d %H:%M", time.localtime((st["mtime_ns"] or 0) / 1e9)), shown))
                else:
                    out.append(repr(shown) if "\n" in shown else shown)
            return [r[1] for r in rows], 0
        if c == "get":
            lvl = None if a.png == "stored" else int(a.png.split(":")[1]) if a.png.startswith("zlib:") and a.png[5:].isdigit() and 1 <= int(a.png[5:]) <= 9 else -1
            if lvl == -1: raise Refused("--png takes stored or zlib:1..9")
            paths = []
            for p in a.paths:
                sub = [p] if p in arc.names else arc.walk(p)
                if not sub: raise NotFound(p)
                paths += sub
            single = a.to != "-" and len(paths) == 1 and not os.path.isdir(a.to) and a.paths[0] in arc.names and os.path.splitext(a.to)[1]
            if a.to != "-": root = fence.allow(os.path.dirname(os.path.abspath(a.to)) if single else a.to, "get target")
            tot = 0; res = []
            for p in paths:
                st = arc.stat(p); dst = None if a.to == "-" else os.path.abspath(a.to) if single else os.path.join(root, p)
                if a.dry:
                    out.append("would write %r -> %s (%s)" % (p, dst or "standard output", "original bytes, %d" % st["size"] if st["kind"] == "file" else "PNG")); res.append((p, st["size"])); continue
                data = arc.export(p, lvl); tot += len(data)
                if a.to == "-":
                    sys.stdout.buffer.write(data); sys.stdout.buffer.flush(); continue
                fence.mkdir(os.path.dirname(dst)); fence.write_file(dst, data)
                if st["mtime_ns"]: fence.utime(dst, st["mtime_ns"])
                out.append("%r  %d bytes  %s" % (p, len(data), "original bytes" if st["kind"] == "file" else "PNG, stored image data" if lvl is None else "PNG, zlib level %d" % lvl)); res.append((p, len(data)))
            if a.to != "-": out.append("-n: %d files would be written, none was" % len(paths) if a.dry else "got %d files, %s" % (len(paths), mb(tot)))
            return res, 0
        if c == "rm":
            R = []
            for p in a.paths:
                pins = arc._pins(); dep = arc.dependants(); before = arc._needed(); keys = [arc._okey(arc.names[q]) for q in ([p] if p in arc.names else arc.walk(p))]; n = arc.delete(p, a.r); after = arc._needed()
                hid = [k for k in keys if k in after and len(pins[k]) <= 1]; freed = sum(arc.reps[k]["rec"]["sz"] for k in before - after if k in arc.reps)
                out.append("%s %d name%s under %r: %s" % ("would remove" if dry else "removed", n, "" if n == 1 else "s", p, "; ".join(
                    ["kept as a hidden base for %d pictures, %s" % (len(dep.get(k, ())), mb(arc.reps[k]["rec"]["sz"])) for k in hid] + ["%s become collectable; gc frees them after %s days" % (mb(freed), arc.settings_for(None)[0]["gc_grace_days"])])))
                R.append(dict(path=p, names=n, hidden=len(hid), collectable=freed))
            if dry: out.append("-n: nothing was written")
            return R, 0
        if c == "mv":
            res = arc.rename(a.old, a.new, a.force); moved = [q for _, q in res["moved"]]; pins = arc._pins(); d = sum(1 for p in moved if arc.drift(p, arc.names[p], pins)[0])
            out.append("%s %r -> %r (%d name%s, one journal record)%s%s" % ("would rename" if dry else "renamed", a.old, a.new, len(moved), "" if len(moved) == 1 else "s", "; %d pictures no longer match the settings; see stats" % d if d else "",
                                                                         "; -n: nothing was written" if dry else ""))
            out.extend("--force %sreplace%s the name %r: its picture has no name any more and gc may collect it" % (W, "" if dry else "d", q) for q in res["replaced"])
            return dict(moved=len(moved), drift=d, replaced=res["replaced"]), 0
        if c == "verify":
            R = arc.verify("quick" if a.quick else "full", a.paths or None, a.against, a.subset)
            if a.independent:
                o = os.path.join(arc.root, "log", "check-%d.json" % time.time()); wr = not a.dry and os.path.isdir(os.path.dirname(o))
                r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "imgarc_check.py"), arc.root] + (["--out", o] if wr else []), capture_output=True, text=True)
                R["independent_exit"] = r.returncode; ind = json.load(open(o))["names"] if wr and os.path.exists(o) else None
                R["independent_differs"] = [p for p in arc.names if ind.get(p) != arc.names[p].get("rh", arc.names[p]["o"])] if ind is not None else []; R["ok"] = R["ok"] and r.returncode == 0 and not R["independent_differs"]
                out.append("independent reader: exit %d%s" % (r.returncode, ", %d of %d names with the same hash" % (len(arc.names) - len(R["independent_differs"]), len(arc.names)) if ind is not None else " (its per-name file was not written)"))
            out.extend("journal: " + x for x in R["journal"]); out.extend("damaged object %s (%s): %d names unreadable%s" % (k, v["stage"], len(v["names"]), "".join("\n    %r" % n for n in v["names"][:20])) for k, v in R["damaged"].items())
            out.extend("FAILED %r: %s" % f for f in R["failures"]); out.extend("DIFFERS from its source: %r" % p for p in R["differs"]); out.extend("source missing: %r" % p for p in R["source_missing"]); out.extend("source changed since it was packed: %r" % p for p in R["source_changed"])
            out.extend("NOT IN THE ARCHIVE: %r" % p for p in R["not_in_archive"][:200]); out.extend("SOURCE COULD NOT BE LISTED OR READ: %r (%s)" % pr for pr in R["source_unlistable"])
            if R["orphans"]: out.append("%d files in obj/ without a record (left alone)" % len(R["orphans"]))
            if a.against: out.append("against %s: %d identical, %d differ, %d source missing, %d source changed, %s" % (a.against, R["identical"], len(R["differs"]), len(R["source_missing"]), len(R["source_changed"]),
                                       "source pictures without a name were not looked for (--subset)" if a.subset else "%d source pictures not in the archive, %d source folders or files that could not be listed" % (len(R["not_in_archive"]), len(R["source_unlistable"]))))
            out.append("verify (%s): %d names, %d object files, %d condemned, %d failures" % (R["level"], R["names"], R["objects"], R["condemned"], len(R["failures"]) + len(R["differs"]) + len(R["damaged"]) + len(R["journal"]) + len(R["not_in_archive"]) + len(R["source_unlistable"])))
            out.extend(arc.notes); return R, 0 if R["ok"] else 1
        if c == "stats":
            R = arc.stats(a.path, a.top)
            out.append("%d names, %s of sources -> %s stored (%.1f %%), journal %s" % (R["names"], mb(R["original"]), mb(R["stored"]), 100 * R["stored"] / max(1, R["original"]), mb(R["journal_bytes"])))
            if a.by in (None, "kind"): out.extend("  %-28s %6d names %14s -> %14s" % (k, v[0], mb(v[1]), mb(v[2])) for k, v in sorted(R["by_kind"].items()))
            if a.by in (None, "form"): out.extend("  %-28s %6d names %14s" % (f, R["by_form"].get(f, 0), mb(R["by_form_bytes"].get(f, 0))) for f in sorted(set(R["by_form"]) | set(R["by_form_bytes"])))
            if a.by in (None, "depth"): out.append("chain depth: " + ", ".join("%s: %d" % kv for kv in sorted(R["depth"].items())))
            if a.by == "folder": out.extend("  %6d names %14s -> %14s  %r" % (v[0], mb(v[1]), mb(v[2]), k) for k, v in sorted(R["by_folder"].items(), key=lambda kv: kv[1][2] - kv[1][1]))
            out.extend("  deepest: depth %d %r" % dp for dp in R["deepest"] if dp[0]); out.extend("  one damaged file %s.. would lose %d names (%s of sources); %d built directly on it" % (m["id"], m["names_lost"], mb(m["source_bytes_lost"]), m["direct"]) for m in R["most_dependants"])
            out.append("hidden bases (stored only because others are built on them): %d, %s; condemned %s; wrapped pictures waiting for repack: %d; metadata (skeletons) %s" % (len(R["hidden"]), mb(R["hidden_bytes"]), mb(R["condemned_bytes"]), R["waiting"], mb(R["skeleton_bytes"])))
            out.append("drift: %d names the settings no longer ALLOW, %d that COULD BE SMALLER or are not in the form the settings ask for (both: `repack`), %d the settings ask for what CANNOT BE DONE" % (len(R["drift_required"]), len(R["drift_smaller"]), len(R["drift_cannot"])))
            out.extend("  not allowed: %r (%s)" % (p, "; ".join(w)) for p, w in R["drift_required"][:a.top]); out.extend("  could be smaller: %r (%s)" % (p, "; ".join(w)) for p, w in R["drift_smaller"][:a.top])
            out.extend("  cannot be done: %r (%s)" % (p, "; ".join(w)) for p, w in R["drift_cannot"][:a.top]); out.append(LOOSE); return R, 0
        if c == "config":
            if arc.cfg_error: raise Refused(arc.cfg_error + " (reading the archive does not need the file; showing the settings does)")
            v, src = arc.settings_for(a.path); out.extend("%-14s = %-10s %s" % (k, settings.show(k, v[k]), src[k]) for k in settings.DEFAULTS); out.append("equals: " + arc.cfg.preset_of(v)); return dict(values=v, sources=src), 0
        if c == "set":
            old = arc.cfg.table(); od = {k: v for k, (v, _) in arc.cfg.d.items()}
            if a.set_preset:                                   # for a pattern: the preset's own keys as a rule; else its whole table, the archive-wide keys left alone
                full = settings.preset(a.set_preset)
                for k, v in (settings.PRESETS[a.set_preset] if a.pattern else full).items():
                    if k not in settings.ARCHIVE_ONLY: arc.cfg.set(k, v, a.pattern)
            for k in a.unset: arc.cfg.unset(k, a.pattern)
            for kv in a.kv:
                k, v = settings.parse_kv(kv); arc.cfg.set(k, v, a.pattern)
            new = arc.cfg.table(); ch = [(sec, k, old.get((sec, k)), new.get((sec, k))) for sec, k in sorted(set(old) | set(new)) if old.get((sec, k)) != new.get((sec, k))]
            if not dry: arc.save_settings()
            for sec, k, x, y in ch:
                out.append("  %s %s: %s -> %s   (%s)" % (sec or "[defaults]", k, "not set" if x is None else settings.show(k, x), "not set" if y is None else settings.show(k, y), settings.effect(k, od[k] if x is None else x, od[k] if y is None else y)))
            if a.pattern:
                rx = settings.pat_re(a.pattern); n = sum(1 for p in arc.names if rx.fullmatch(p)); out.append("  the pattern %r matches %d stored name%s%s" % (a.pattern, n, "" if n == 1 else "s", "" if n else " (a folder is matched with 'folder/**')"))
                for k in sorted({k for _, k, _, _ in ch}):
                    if arc.cfg.later(k, a.pattern): out.append("  %s is also set by the later rule%s %s; where both match, the later one wins" % (k, "" if len(arc.cfg.later(k, a.pattern)) == 1 else "s", ", ".join(repr(x) for x in arc.cfg.later(k, a.pattern))))
            pins = arc._pins(); dr = [arc.drift(p, put, pins) for p, put in arc.names.items()]; d = sum(1 for x in dr if x[0]); sm = sum(1 for x in dr if x[1] and not x[0])
            out.append("%s; %d stored names are no longer allowed and %d more could be smaller or are in another form than asked for: `repack` handles both (see stats). %s" % (
                "-n: settings NOT written (%d change%s shown)" % (len(ch), "" if len(ch) == 1 else "s") if dry else "settings written" if ch else "nothing changed", d, sm, LOOSE)); return dict(drift=d, smaller=sm, changed=[list(x) for x in ch]), 0
        if c == "repack":
            R = arc.repack(a.paths or None, only_required=a.only_required, replan=a.replan, free_hidden=a.free_hidden, pixels=a.pixels, dry=dry)
            out.append(repack_line(a, R, dry)); out.extend("cannot be done: %r (%s)" % x for x in R["cannot"][:10]); out.extend(R.get("notes", []))
            if not (R["plan"]["png"] or R["plan"]["files"] or R["plan"]["pixels"] or R["plan"]["metadata"]): out.append("nothing to do: every name in scope is stored as the settings allow. " + LOOSE)
            if dry: out.append("-n: no name, object or journal record was written; the coded streams of the plan are in the cache")
            if R.get("stopped"): out.append("%s (%d names re-pinned so far; they stay)" % (R["stopped"], R["files"]))
            run_note(a, arc, out); return R, 3 if R.get("stopped") else 0
        if c == "gc":
            R = arc.gc(a.grace, a.gc_cache)
            out.append("gc%s: %d files needed (%s); newly condemned %d (%s); deleted %d (%s); kept again %d; waiting %d%s%s%s" % (" would" if dry else "", R["needed"], mb(R["needed_bytes"]), R["condemned"], mb(R["condemned_bytes"]), R["deleted"], mb(R["deleted_bytes"]), R["kept"],
                       len(R["waiting"]), " (first deletable %s)" % min(w[1] for w in R["waiting"]) if R["waiting"] else "", "; cache emptied (%d files)" % R["cache_deleted"] if a.gc_cache else "", "; -n: nothing was written or deleted" if dry else "")); return R, 0
    finally:
        a.notes = list(arc.notes); arc.close()


def main(argv=None):
    a = parser().parse_args(argv); out = []; a.notes = []; fence.frozen = bool(a.dry and a.cmd not in ("pack", "repack", "explain"))
    try:
        R, rc = cmd(a, out)
    except TimeCap as e:
        R, rc = dict(stopped=str(e)), 3; out.append(str(e))
    except Refused as e:
        R, rc = dict(refused=str(e)), 2; out.append("refused: %s" % e)
    except NotFound as e:
        R, rc = dict(error=str(e)), 2; out.append(str(e))
    except ImgArcError as e:
        R, rc = dict(error=str(e)), 1; out.append("error: %s" % e)
    finally:
        fence.frozen = False
    for n in a.notes:
        if n not in out: print("note: " + n, file=sys.stderr)
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(errors="surrogateescape")       # a name that is not UTF-8 is printed as its own bytes
    print(json.dumps(R, default=str) if a.json else "\n".join(str(x) for x in out), file=sys.stderr if a.cmd == "get" and a.to == "-" else sys.stdout)    # get --to -: stdout carries the picture alone
    return rc


if __name__ == "__main__":
    sys.exit(main())
