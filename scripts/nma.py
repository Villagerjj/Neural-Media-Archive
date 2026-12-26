#!/usr/bin/env python3
"""nma: the Neural Media Archive in one command.

  nma init                 make the encrypted store (gocryptfs, asks for a new password) and the Syncthing ignore file
  nma open                 unlock the store (asks for the password)
  nma build SRC            pack folder SRC into the archive, mirroring its tree exactly; SRC is remembered
  nma update [--prune]     pack whatever is new or changed in every remembered folder; --prune also removes names whose
                           source file is gone
  nma mount [DIR]          read-only view of the archive at DIR (default ~/Media-Archive), in the foreground
  nma classes [--stamp]    files per sync class; --stamp sets the mtimes that make Syncthing pull providers first
  nma export PATH... [--to DIR]   write archive names out as files (audio-stage names rebuilt and checked)
  nma audio plan|apply|status|gc|off|scan   the audio stage (shared soundtracks stored once; see below)
  nma close                unmount the view and lock the store

AUDIO STAGE (nvc/nma/audio.py; owner rulings 2026-11-28): videos whose soundtrack is the same mix as a better or equal copy
in another video play that copy's packets (whole tracks only, never re-encoded, loudness kept); the shared track is stored
once.  nma audio scan     refresh the research index (fingerprints, matches, pairwise ranking; heavy: run it detached)
         nma audio plan     whole-track candidates checked over the whole track -> <plain>/local/audio-plan.json
         nma audio apply    build objects + maps for the plan (build and update do this on their own when a plan exists)
         nma audio status / gc / off   what is stored / remove unreferenced audio objects / drop the plan and every map
         nma audio set splice=on|off lowq=on|off   OPTIONS, default off: splice parts of tracks (shared intros, a better copy
                            that is shorter or longer); match low-quality copies on their low band (with a warning)
         nma audio exclude|include PATH...   names that always keep their own audio
         nma audio review [--confirm]   PREFLIGHT when an option is on: list + listening clips of every name that would change
                            (<plain>/local/audio-review/, review.json); build / update stop until it is confirmed (or --yes)
Names the audio stage holds are not imgarc names: build and update pack with  imgarc pack --exclude-from  those names.

Paths live in ~/.config/nma/config.json. Pictures are coded by scripts/imgarc.py (lossless: PNG pixels + metadata,
JPEG through JPEG XL's reversible recompression); every other file, video included, is stored as it is for now."""
import argparse, collections, json, os, stat, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); sys.path.insert(0, REPO)
H = os.path.expanduser("~")
from nvc.nma import config as nma_cfg

CFG = nma_cfg.CFG_PATH()
PASS = ["-passfile", os.environ["NMA_PASSFILE"]] if os.environ.get("NMA_PASSFILE") else []     # tests only
DEFAULT = nma_cfg.DEFAULT
STIGNORE = ["// nma: machine-local parts of the archive never sync", "/store/tmp", "/store/cache", "/store/log", "/store/local"]


def cfg():
    return nma_cfg.load_cfg(os.environ.get("NMA_CONFIG") or CFG)


def save(c):
    nma_cfg.save_cfg(c, os.environ.get("NMA_CONFIG") or CFG)


def mounted(d):
    return subprocess.run(["mountpoint", "-q", d]).returncode == 0


def need_open(c):
    if not mounted(c["plain"]): sys.exit("the store is locked: run  nma open")


def imgarc(c, *args):
    cmd = [sys.executable, "-W", "ignore", "-u", os.path.join(HERE, "imgarc.py"), "-a", c["plain"], "--cache", c["cache"]]
    os.makedirs(c["cache"], exist_ok=True)
    return subprocess.run(cmd + list(args)).returncode


def cmd_init(c, a):
    if os.path.exists(os.path.join(c["cipher"], "gocryptfs.conf")): sys.exit("%s is already a store" % c["cipher"])
    os.makedirs(c["cipher"], exist_ok=True)
    # plain names: inside the archive every name is a hash or a fixed word, and Syncthing must see tmp/ cache/ log/ local/ to skip them
    if subprocess.run(["gocryptfs", "-init", "-plaintextnames", *PASS, c["cipher"]]).returncode: sys.exit("gocryptfs -init failed")
    ign = os.path.join(os.path.dirname(c["cipher"]), ".stignore")
    old = open(ign).read().splitlines() if os.path.exists(ign) else []
    with open(ign, "w") as f:
        f.write("\n".join(old + [l for l in STIGNORE if l not in old]) + "\n")
    save(c); print("store made at %s; next: nma open" % c["cipher"])


def cmd_open(c, a):
    if mounted(c["plain"]): print("already open at %s" % c["plain"]); return
    os.makedirs(c["plain"], exist_ok=True)
    if subprocess.run(["gocryptfs", *PASS, c["cipher"], c["plain"]]).returncode: sys.exit("could not unlock the store")


def plan_file(c):
    return os.path.join(c["plain"], "local", "audio-plan.json")


def review_dir(c):
    return os.path.join(c["plain"], "local", "audio-review")


def review_ok_file(c):
    return os.path.join(c["plain"], "local", "audio-review-ok.json")


def review_gate(c, P, yes=False):
    """PREFLIGHT: with splicing or low-quality matching on, the names they would change must be reviewed and confirmed before
    anything is encoded.  Confirmed = the review fingerprint of the current plan + settings was confirmed (nma audio review
    --confirm, or --yes).  Otherwise the review list and clips are written, and the run stops (or asks, on a terminal)."""
    from nvc.nma import audio
    sets = audio.settings(c); items = audio.review_items(P, sets)
    if not items: return True
    fp = audio.fingerprint(items)
    try:
        if json.load(open(review_ok_file(c)))["fingerprint"] == fp: return True
    except (OSError, ValueError, KeyError):
        pass
    if yes:
        confirm(c, fp, "--yes"); return True
    st = audio.Store(c["plain"], c["cache"]); R = audio.review(st, P, sets, review_dir(c), log=lambda m: print(m, flush=True))
    print(audio.review_text(R)); print("review list and clips: %s (review.json for tools)" % review_dir(c))
    if sys.stdin.isatty():
        if input("Listen to the clips. Type yes to go on with these %d names, anything else stops: " % len(items)).strip().lower() == "yes":
            confirm(c, R["fingerprint"], "prompt"); return True
    print("stopped before anything was encoded: confirm with  nma audio review --confirm  (or --yes), exclude names with  nma audio exclude PATH, "
          "or switch off with  nma audio set splice=off / lowq=off"); sys.exit(2)


def confirm(c, fp, how):
    os.makedirs(os.path.dirname(review_ok_file(c)), exist_ok=True)
    with open(review_ok_file(c), "w") as f: json.dump(dict(fingerprint=fp, how=how, at=int(__import__("time").time())), f)


def audio_stage(c, prune=False, yes=False):
    """apply the audio plan (when there is one) -> the file of claimed names for imgarc pack --exclude-from, or None; then the
    claimed names that imgarc still holds are removed from imgarc (their whole-file objects go at the next gc)."""
    from nvc.nma import audio
    st = audio.Store(c["plain"], c["cache"]); pf = plan_file(c)
    if not os.path.exists(pf) and not st.maps: return None
    P = json.load(open(pf)) if os.path.exists(pf) else dict(version=2, members=[], providers={})
    if P.get("version", 1) < 2: sys.exit("the audio plan is from an older nma: run  nma audio plan  again")
    review_gate(c, P, yes)
    claims, failed, dropped = st.apply(P, audio.settings(c), log=lambda m: print(m, flush=True), prune=prune)
    print("audio stage: %d names held, %d failed (kept as ordinary names), %d given back to imgarc" % (len(claims), len(failed), len(dropped)), flush=True)
    cf = os.path.join(c["plain"], "local", "audio-claims.txt")
    with open(cf + ".tmp", "w", encoding="utf-8", errors="surrogateescape") as f:
        f.write("".join(p + "\n" for p in claims))
    os.replace(cf + ".tmp", cf)
    if claims and os.path.exists(os.path.join(c["plain"], "FORMAT")):
        from nvc.imgarc import Archive
        ar = Archive(c["plain"]); both = [p for p in claims if p in ar.names]; ar.close()
        for i in range(0, len(both), 200):
            imgarc(c, "rm", *both[i:i + 200])
    return cf


def video_stage(c, sources, audio_claims=()):
    """When video_mode == 'unified_blk', encode videos in parallel into NVBV bundles
    (whole-file + remux-twin dedup, LOAD_FILE variant-pair deltas, per-level fast priors,
    and unified probability networks) and return the set of claimed paths."""
    from nvc.nma import vault_encode, video
    vs = video.VideoStore(c["plain"], c["cache"])
    if c.get("video_mode", "passthrough") != "unified_blk":
        return set(vs.maps)
    audio_set = set(audio_claims)
    prior_name = c.get("video_speed", "vault_turbo")
    workers = int(c.get("video_threads", 12))
    for src in sources:
        if not os.path.isdir(src):
            continue
        rel_list = []
        for r, _, fs in os.walk(src):
            for fn in sorted(fs):
                if os.path.splitext(fn)[1].lower() in video.VIDEO_EXTS:
                    rel = os.path.relpath(os.path.join(r, fn), src)
                    if rel not in audio_set:
                        rel_list.append(rel)
        if rel_list:
            vault_encode.encode_folder_parallel(
                src, c["plain"], c["cache"], cfg=c, workers=workers, prior_name=prior_name,
                only_paths=rel_list, log=lambda m: print(m, flush=True),
            )
    vs.load()
    claims = set(vs.maps)
    if claims and os.path.exists(os.path.join(c["plain"], "FORMAT")):
        from nvc.imgarc import Archive
        ar = Archive(c["plain"]); both = [p for p in claims if p in ar.names]; ar.close()
        for i in range(0, len(both), 200):
            imgarc(c, "rm", *both[i:i + 200])
    return claims


def write_claims(c, audio_cf, video_claims):
    names = set(video_claims or ())
    if audio_cf and os.path.exists(audio_cf):
        with open(audio_cf, "r", encoding="utf-8", errors="surrogateescape") as f:
            names.update(l.rstrip("\n") for l in f if l.rstrip("\n"))
    if not names:
        return None
    cf = os.path.join(c["plain"], "local", "stage-claims.txt")
    os.makedirs(os.path.dirname(cf), exist_ok=True)
    with open(cf + ".tmp", "w", encoding="utf-8", errors="surrogateescape") as f:
        f.write("".join(p + "\n" for p in sorted(names)))
    os.replace(cf + ".tmp", cf)
    return cf


def pack(c, src, cf):
    return imgarc(c, "pack", src, "--root", src, *(["--exclude-from", cf] if cf else []))


def ensure_archive(c):
    if not os.path.exists(os.path.join(c["plain"], "FORMAT")) and (imgarc(c, "init") or imgarc(c, "set", "other=keep")): sys.exit("could not make the archive")


def cmd_build(c, a):
    need_open(c); src = os.path.realpath(a.src)
    if not os.path.isdir(src): sys.exit("%s is not a folder" % src)
    if src not in c["sources"]: c["sources"].append(src); save(c)
    ensure_archive(c)
    acf = audio_stage(c, yes=a.yes)
    aclaims = open(acf, encoding="utf-8", errors="surrogateescape").read().splitlines() if acf and os.path.exists(acf) else []
    vclaims = video_stage(c, [src], audio_claims=aclaims)
    cf = write_claims(c, acf, vclaims)
    sys.exit(pack(c, src, cf))


def cmd_update(c, a):
    need_open(c); rc = 0
    if not c["sources"]: sys.exit("nothing to update: no folder was built yet (nma build SRC)")
    offline = [s for s in c["sources"] if not os.path.isdir(s)]
    if offline:
        print("ERROR: offline or missing source root(s): %s" % ", ".join(offline), file=sys.stderr)
        if a.prune:
            print("prune aborted: refusing to prune while any source root is offline.", file=sys.stderr)
        sys.exit(2)
    acf = audio_stage(c, prune=a.prune, yes=a.yes)
    aclaims = open(acf, encoding="utf-8", errors="surrogateescape").read().splitlines() if acf and os.path.exists(acf) else []
    vclaims = video_stage(c, c["sources"], audio_claims=aclaims)
    cf = write_claims(c, acf, vclaims)
    for src in c["sources"]:
        print("== %s" % src, flush=True); rc = max(rc, pack(c, src, cf))
    if a.prune:
        if rc != 0 or any(not os.path.isdir(s) for s in c["sources"]):
            print("prune aborted: source scan/pack had errors (rc=%d)." % rc, file=sys.stderr)
            sys.exit(max(rc, 2))
        from nvc.imgarc import Archive
        ar = Archive(c["plain"]); gone = [p for p in ar.names if not any(os.path.lexists(os.path.join(s, p)) for s in c["sources"])]; ar.close()
        print("prune: %d names whose source file is gone" % len(gone))
        for i in range(0, len(gone), 200):
            rc = max(rc, imgarc(c, "rm", *gone[i:i + 200]))
    sys.exit(rc)


def cmd_export(c, a):
    need_open(c); os.makedirs(a.to, exist_ok=True); rc = 0
    from nvc.nma import mount as nma_mount
    view = nma_mount.View(c["plain"], cache=c["cache"])
    try:
        dest_root = os.path.realpath(a.to)
        for raw_p in a.paths:
            rel = raw_p.strip("/")
            if not rel or any(seg == ".." for seg in rel.split("/")):
                print("%s: invalid export path" % raw_p); rc = 1; continue
            out = os.path.realpath(os.path.join(dest_root, rel))
            if out != dest_root and not out.startswith(dest_root + os.sep):
                print("%s: path escapes export directory" % raw_p); rc = 1; continue
            try:
                st = view.getattr("/" + rel)
                if not stat.S_ISREG(st["st_mode"]):
                    print("%s: not a regular file" % rel); rc = 1; continue
                fh = view.open("/" + rel, os.O_RDONLY)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = out + ".%d.tmp" % os.getpid()
                try:
                    sz = st["st_size"]
                    with open(tmp, "wb") as f:
                        off = 0
                        while off < sz:
                            chunk = view.read("/" + rel, 1 << 20, off, fh)
                            if not chunk:
                                break
                            f.write(chunk)
                            off += len(chunk)
                        f.flush(); os.fsync(f.fileno())
                    os.replace(tmp, out)
                except Exception:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                    raise
                finally:
                    view.release("/" + rel, fh)
                print("%s -> %s" % (rel, out))
            except Exception as e:                       # noqa: BLE001
                print("%s: %s" % (rel, e)); rc = 1
    finally:
        view.destroy("/")
    sys.exit(rc)


def cmd_audio(c, a):
    from nvc.nma import audio
    research = a.research or c["audio_research"]
    if a.what == "scan":
        py = [sys.executable, "-u", c["audio_tool"]]; rc = 0; os.makedirs(research, exist_ok=True)
        for src in c["sources"]:
            for step in ("scan", "match", "rank"):
                print("== audiodedup %s %s" % (step, src), flush=True); rc = subprocess.run(py + [step, "--src", src, "--out", research, "--walk"]).returncode
                if rc: sys.exit("audiodedup %s failed" % step)
        sys.exit(rc)
    need_open(c); st = audio.Store(c["plain"], c["cache"]); pf = plan_file(c)
    if a.what == "plan":
        if not c["sources"]: sys.exit("no source folder yet: the plan is made for the remembered sources (nma build SRC remembers one)")
        ensure_archive(c)                                  # imgarc init needs an empty folder: make the archive before the plan file
        only = set(l.rstrip("\n") for l in open(a.only)) if a.only else None
        sets = audio.settings(c)
        P = audio.plan(research, c["sources"], log=lambda m: print(m, flush=True), only=only, splice=sets["audio_splice"], lowq=sets["audio_lowq_match"])
        os.makedirs(os.path.dirname(pf), exist_ok=True)
        with open(pf + ".tmp", "w") as f: json.dump(P, f, indent=1)
        os.replace(pf + ".tmp", pf); s = P["summary"]
        print("audio plan -> %s\n  %d providers, %d names, %d contents use another file's audio (%d whole, %d spliced; %d with a better soundtrack), "
              "about %.1f MB of audio saved; %d names need review; %d refused:" % (
            pf, s["providers"], s["names"], s["leecher_contents"], s["whole_leechers"], s["splices"], s["upgraded_contents"], s["saved_audio_bytes_est"] / 1e6, s["review_names"], len(P["refused"])))
        for r in P["refused"]: print("   %s <- %s%s: %s" % (r["name"], r["provider"], " %s" % r["span"] if "span" in r else "", r["why"]))
        for w in ([audio.SPLICE_WARNING] if sets["audio_splice"] else []) + ([audio.LOWQ_WARNING] if sets["audio_lowq_match"] else []): print("WARNING: " + w)
        print("next: nma audio review (when names need review), then nma build / nma update")
    elif a.what == "apply":
        audio_stage(c, prune=a.prune, yes=a.yes)
    elif a.what == "status":
        print(audio.status(st, json.load(open(pf)) if os.path.exists(pf) else None, audio.settings(c)))
    elif a.what == "review":
        if not os.path.exists(pf): sys.exit("no audio plan: nma audio plan")
        P = json.load(open(pf)); sets = audio.settings(c); items = audio.review_items(P, sets)
        if a.confirm or a.yes:
            confirm(c, audio.fingerprint(items), "review --confirm"); print("confirmed %d names (fingerprint %s)" % (len(items), audio.fingerprint(items))); return
        if not items: print("nothing to review (splice %s, low-quality matching %s)" % (sets["audio_splice"], sets["audio_lowq_match"])); return
        R = audio.review(st, P, sets, review_dir(c), clips=not a.no_clips, log=lambda m: print(m, flush=True))
        print(audio.review_text(R)); print("review list and clips: %s (review.json for tools)" % review_dir(c))
    elif a.what in ("set", "settings"):
        for kv in a.args:
            k, _, v = kv.partition("="); k = {"splice": "audio_splice", "lowq": "audio_lowq_match"}.get(k, k)
            if k not in ("audio_splice", "audio_lowq_match") or v not in ("on", "off"): sys.exit("usage: nma audio set splice=on|off lowq=on|off")
            c[k] = v == "on"
            if k == "audio_lowq_match" and c[k]: print("WARNING: " + audio.LOWQ_WARNING)
            if k == "audio_splice" and c[k]: print("WARNING: " + audio.SPLICE_WARNING)
        if a.args:
            save(c); print("saved; run  nma audio plan  again so the plan covers the new settings" if any(x.endswith("=on") for x in a.args) else "saved")
        print(json.dumps(audio.settings(c), indent=1))
    elif a.what in ("exclude", "include"):
        ex = list(c.get("audio_exclude", []))
        for p in a.args:
            p = p.strip("/")
            if a.what == "exclude" and p not in ex: ex.append(p)
            if a.what == "include" and p in ex: ex.remove(p)
        c["audio_exclude"] = ex; save(c); print("%d names keep their own audio:\n%s" % (len(ex), "\n".join(ex)))
    elif a.what == "gc":
        print("audio gc: %.1f MB freed" % (st.gc() / 1e6))
    elif a.what == "off":
        if os.path.exists(pf): os.unlink(pf)
        audio_stage(c); print("audio plan removed; every name went back to imgarc's next pack (run nma update, then nma audio gc)")


def cmd_mount(c, a):
    need_open(c); d = a.dir or c["view"]; os.makedirs(d, exist_ok=True)
    from nvc.nma.mount import mount
    print("view at %s (read-write overlay); Ctrl-C or  fusermount3 -u %s  to stop" % (d, d), flush=True)
    mount(c["plain"], d, log=lambda m: print(m, flush=True), cache=c["cache"])


def cmd_classes(c, a):
    need_open(c)
    from nvc.imgarc import Archive
    from nvc.nma import audio, classes, models, video
    ar = Archive(c["plain"]); print(classes.report(ar))
    ms = models.ModelStore(c["plain"]); mn = collections.Counter(); mb = collections.Counter(); done = 0
    for f, cl, sz in ms.objects():
        mn[cl] += 1; mb[cl] += sz; t = models.STAMP[cl]
        if a.stamp and int(os.stat(f).st_mtime) != t: os.utime(f, (t, t)); done += 1
    for cl in ("provider", "cargo"):
        if mn[cl]: print("%-10s %7d files %10.1f MB  (models / LoRAs)" % (cl, mn[cl], mb[cl] / 1e6))
    st = audio.Store(c["plain"], c["cache"]); n = collections.Counter(); b = collections.Counter()
    for f, cl, sz in st.objects():
        n[cl] += 1; b[cl] += sz; t = audio.STAMP[cl]
        if a.stamp and int(os.stat(f).st_mtime) != t: os.utime(f, (t, t)); done += 1
    for cl in ("provider", "leecher"):
        if n[cl]: print("%-10s %7d files %10.1f MB  (audio stage)" % (cl, n[cl], b[cl] / 1e6))
    if st.maps: print("%-10s %7d maps  (audio stage, newest: arrive after their objects)" % ("map", len(st.maps)))
    vs = video.VideoStore(c["plain"], c["cache"]); vn = collections.Counter(); vb = collections.Counter()
    for f, cl, sz in vs.objects():
        vn[cl] += 1; vb[cl] += sz; t = video.STAMP[cl]
        if a.stamp and int(os.stat(f).st_mtime) != t: os.utime(f, (t, t)); done += 1
    for cl in ("provider", "cargo", "standalone", "leecher"):
        if vn[cl]: print("%-10s %7d files %10.1f MB  (video stage)" % (cl, vn[cl], vb[cl] / 1e6))
    if vs.maps: print("%-10s %7d maps  (video stage, newest: arrive after their objects)" % ("map", len(vs.maps)))
    if a.stamp: print("stamped %d files" % (classes.stamp(ar) + done))
    ar.close()


def cmd_video(c, a):
    from nvc.nma import vault_encode, video
    if a.what == "scan":
        srcs = [os.path.realpath(a.src)] if a.src else c.get("sources", [])
        if not srcs: sys.exit("no source folder given (nma video scan [SRC])")
        for s in srcs:
            res = video.scan_video_dedup_candidates(s, same_folder_only=not a.cross_folder, log=lambda m: print(m, flush=True))
            print(json.dumps(res, indent=1))
    elif a.what == "compress":
        need_open(c)
        srcs = [os.path.realpath(a.src)] if a.src else c.get("sources", [])
        if not srcs: sys.exit("no source folder given (nma video compress [SRC])")
        prior = a.prior or c.get("video_speed", "evolved_turbo")
        workers = a.workers or int(c.get("video_threads", 12))
        for s in srcs:
            rep = vault_encode.encode_folder_parallel(
                s, c["plain"], c["cache"], cfg=c, workers=workers, prior_name=prior,
                max_frames=a.max_frames, log=lambda m: print(m, flush=True),
            )
            print("video compress summary:", json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=1))
    elif a.what == "status":
        need_open(c)
        vs = video.VideoStore(c["plain"], c["cache"])
        objs = list(vs.objects())
        print("video stage: %d mapped names, %d object files (%.1f MB)" % (len(vs.maps), len(objs), sum(o[2] for o in objs) / 1e6))


def cmd_close(c, a):
    for d in (c["view"], c["plain"]):
        if mounted(d): subprocess.run(["fusermount3", "-u", d]); print("unmounted %s" % d)


def cmd_config(c, a):
    if a.kv:
        for item in a.kv:
            k, sep, v = item.partition("=")
            if not sep or k not in DEFAULT:
                sys.exit("unknown or invalid setting %r (valid keys: %s)" % (item, ", ".join(sorted(DEFAULT))))
            cur = DEFAULT[k]
            if isinstance(cur, bool):
                if v.lower() in ("1", "true", "yes", "on"): c[k] = True
                elif v.lower() in ("0", "false", "no", "off"): c[k] = False
                else: sys.exit("setting %s expects on/off" % k)
            elif isinstance(cur, int):
                c[k] = "unlimited" if (k == "img_chain" and v == "unlimited") else int(v)
            elif isinstance(cur, float):
                c[k] = float(v)
            elif isinstance(cur, list):
                c[k] = json.loads(v)
            else:
                c[k] = v
        save(c)
    print(json.dumps(c, indent=1))


def cmd_gui(c, a):
    from nvc.nma.gui import run_gui
    sys.exit(run_gui())


def main():
    p = argparse.ArgumentParser(prog="nma", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("init"); s.add_parser("open"); s.add_parser("close"); s.add_parser("gui")
    e = s.add_parser("config"); e.add_argument("kv", nargs="*", help="optional key=value settings to save")
    e = s.add_parser("build"); e.add_argument("src"); e.add_argument("--yes", action="store_true", help="confirm the audio review without asking")
    e = s.add_parser("update"); e.add_argument("--prune", action="store_true"); e.add_argument("--yes", action="store_true", help="confirm the audio review without asking")
    s.add_parser("mount").add_argument("dir", nargs="?")
    s.add_parser("classes").add_argument("--stamp", action="store_true")
    e = s.add_parser("export"); e.add_argument("paths", nargs="+"); e.add_argument("--to", default=".")
    e = s.add_parser("video"); e.add_argument("what", choices=("scan", "compress", "status")); e.add_argument("src", nargs="?")
    e.add_argument("--cross-folder", action="store_true", help="scan: also match variant pairs across top-level folders")
    e.add_argument("--workers", type=int, default=0, help="compress: parallel video worker processes")
    e.add_argument("--prior", default="", help="compress: fast prior preset or JSON path (e.g. evolved_turbo, vault_turbo)")
    e.add_argument("--max-frames", type=int, default=None, help="compress: optional frame limit per video (testing)")
    e = s.add_parser("audio"); e.add_argument("what", choices=("plan", "apply", "status", "gc", "off", "scan", "review", "set", "settings", "exclude", "include"))
    e.add_argument("args", nargs="*", help="set: splice=on|off lowq=on|off; exclude / include: archive paths"); e.add_argument("--research")
    e.add_argument("--only", help="plan: file of archive paths to consider (tests)"); e.add_argument("--prune", action="store_true")
    e.add_argument("--confirm", action="store_true", help="review: confirm the current list"); e.add_argument("--yes", action="store_true"); e.add_argument("--no-clips", action="store_true")
    a = p.parse_args(); globals()["cmd_" + a.cmd](cfg(), a)


if __name__ == "__main__":
    main()
