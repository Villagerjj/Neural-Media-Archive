"""AUDIO STAGE of nma: soundtracks shared between videos are stored once (owner idea and rulings, 2026-11-28).

Rulings: audio is NEVER re-encoded: every audio byte presented is a packet of a stored track, stream-copied; each video keeps
its own loudness (the gain between the original and the shared copy is measured; a span is only substituted when it is within
GAIN_TOL_DB, since applying a gain would need a re-encode); a video uses another file's audio only where the same-mix check
passes (every non-silent WIN_S window), otherwise it keeps its own.  Aim: clarity first (the best measured copy: bandwidth,
clipping, bit rate per channel, never file size), space second.  Originals stay in the Vault.

SETTINGS (nma config keys; both default off; a future GUI switches them):
  audio_splice      part of a track may come from another file: shared intros / segments, and a better copy that is shorter
                    or longer than the video (packet-level splice, cut at AAC frame boundaries, refused where not clean)
  audio_lowq_match  copies so degraded that their own coding noise fails the normal same-mix check are matched on their low
                    band only (LOWQ_WARNING)
  audio_exclude     archive paths that always keep their own audio
  When either toggle is on, every affected name must pass a REVIEW (nma audio review: a list + listening clips) before build /
  update writes anything for it.

OBJECTS (under <plain>/audio/, inside the encrypted store; names are hashes):
  obj/<aa>/<sha256>.m4a   PROVIDER: one stored audio track, the best copy's own packets (ffmpeg -c copy, audio only)
  obj/<aa>/<sha256>.res   residual, EXACT mode: the original file with the bytes of its audio packets cut out
  obj/<aa>/<sha256>.vid   residual, REMUX / SPLICE mode: the original file without its audio stream (ffmpeg -c copy)
  obj/<aa>/<sha256>.adts  SPLICE mode: the name's own AAC frames that are kept (ADTS, stream copy)
  map/<sha256(path)[:32]>.json   one per archive name
EXACT  the name's audio packets are the provider's, bit for bit: rebuilt byte for byte (SHA-256 = the Vault original).
REMUX  a not-worse copy of the same mix covers the whole track: residual + provider packets placed at the stored offset.
SPLICE own frames and provider frames joined frame by frame (ADTS), then muxed like REMUX.
REMUX and SPLICE results are recorded by length + SHA-256 and checked at every rebuild.
Names held here are NOT imgarc names: nma packs the rest with  imgarc pack --exclude-from  the claimed names."""
import collections, hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

SAME_MIX_DB = -15.0      # residual after alignment + least-squares gain, below the common bandwidth (as audiodedup.py)
WIN_S = 5.0              # every window this long must pass
SILENT_DB = -50.0        # windows quieter than this (RMS dBFS) are not judged
GAIN_TOL_DB = 0.5        # loudness (EBU R128 integrated) of the shared copy over the span vs the original
LAG_TOL_MS = 8.0         # placement of the rebuilt audio vs the original's (one AAC frame is 21-23 ms; splice grid <= 5 ms)
COVER_TOL_S = 0.06       # whole mode: the provider must cover the whole track to within this
BW_TOL_HZ = 300          # "not worse": provider bandwidth >= own - this, clipping not higher, bit rate per channel >= 95 %
UPGRADE_HZ = 1500        # counted as a clarity upgrade
DUR_TOL_S = 0.05
SPLICE_GRID_MS = 5.0     # splice: the provider's frame grid must fall within this of the name's (else the span is refused)
SPLICE_MIN_S = 8.0       # shorter spans are not spliced
SPLICE_EDGE_S = 0.5      # matched spans (4 s chromaprint windows) are shrunk by this at every inner edge
LOWQ_PROBE_DB = -6.0     # low-quality matching: candidate pairs up to this probe residual ...
LOWQ_BAND_HZ = 4000      # ... must pass LOWQ_BAND_DB below this frequency in every window ...
LOWQ_BAND_DB = -10.0     # (measured 2026-11-28: a 64 kbit/s copy -13.6 dB; different mixes sharing music -1.3 to -4.3 dB)
LOWQ_FULL_DB = -6.0      # ... and stay under this over the full common band
LOWQ_WARNING = ("LOW-QUALITY MATCHING is on: copies whose own coding noise fails the normal same-mix check are matched on "
                "their low band (below %d Hz, residual <= -10 dB) only. A different mix that differs only in high frequencies (a cymbal, a hiss, "
                "a quiet effect) can pass. Listen to every review clip before you confirm." % LOWQ_BAND_HZ)
SPLICE_WARNING = ("SPLICING is on: parts of a video's soundtrack come from another file, joined at AAC frame boundaries without "
                  "re-encoding. A join can click or blur for one frame (about 23 ms). Listen to the seam clips before you confirm.")
SR = 48000
STAMP = {"provider": 946684800, "leecher": 946684800 + 3 * 86400}     # = nvc.nma.classes.STAMP (2000-01-01 / -04)
FF = ["-fflags", "+bitexact", "-flags", "+bitexact"]
SETTINGS = dict(audio_splice=False, audio_lowq_match=False, audio_exclude=[])


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def ffversion():
    return run(["ffmpeg", "-version"], text=True).stdout.split("\n")[0].split(" Copyright")[0]


def probe(p):
    j = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p], text=True).stdout or "{}")
    return j


def apackets(p):
    """[(pos, size)] of the first audio stream's packets, in file order of the stream."""
    j = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pos,size", "-of", "json", p], text=True).stdout or "{}")
    return [(int(k["pos"]), int(k["size"])) for k in j.get("packets", [])]


def stream_hash(p, sel):
    """SHA-256 over the packets (data and timing) of the selected streams, stream copy: identical = the same coded stream."""
    return run(["ffmpeg", "-v", "error", "-nostdin", "-i", p, "-map", "0:" + sel, "-c", "copy", "-f", "framemd5", "-"], text=True).stdout


def ahash(p):
    """hash of the first audio stream's packet DATA only (two files whose audio is the same coded stream)"""
    return run(["ffmpeg", "-v", "error", "-nostdin", "-i", p, "-map", "0:a:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"], text=True).stdout.strip()


def decode(p, t0=0.0, dur=None, mono=True):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", "%.4f" % max(0.0, t0)] + (["-t", "%.4f" % dur] if dur else []) + ["-i", p, "-map", "0:a:0",
           "-ac", "1" if mono else "2", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(run(cmd, timeout=1800).stdout, np.float32)


def loudness(p, t0=None, dur=None):
    """EBU R128 integrated loudness (LUFS) of the first audio stream, over [t0, t0 + dur) when given."""
    cmd = ["ffmpeg", "-nostats", "-nostdin"] + (["-ss", "%.4f" % t0] if t0 else []) + (["-t", "%.4f" % dur] if dur else []) + ["-i", p, "-map", "0:a:0",
           "-af", "ebur128", "-f", "null", "-"]
    e = run(cmd, text=True, timeout=1800).stderr; i = e.rfind("Integrated loudness:")
    try:
        return float(e[i:].split("I:")[1].split("LUFS")[0])
    except (IndexError, ValueError):
        return None


def lag_ms(x, y, maxlag=4800):
    """y[i - lag] ~ x[i]: how much later y must be placed to match x, ms (FFT cross-correlation, +-0.1 s)."""
    n = min(len(x), len(y))
    if n < SR: return None
    x = x[:n].astype(np.float64); y = y[:n].astype(np.float64); N = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(x, N) * np.conj(np.fft.rfft(y, N)), N); c = np.concatenate([c[-maxlag:], c[:maxlag + 1]])
    return float((np.argmax(c) - maxlag) / SR * 1000)


def bandwidth(x):
    """Hz where the long-term spectrum falls 50 dB under its 1-4 kHz level (as audiodedup.measures)."""
    n = 4096
    if len(x) < 4 * n: return 0
    fr = x[:len(x) // n * n].reshape(-1, n) * np.hanning(n); P = (np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(0) + 1e-20
    f = np.fft.rfftfreq(n, 1 / SR); db = 10 * np.log10(P); ref = db[(f > 1000) & (f < 4000)].mean(); k = np.convolve(db, np.ones(8) / 8, "same")
    a = np.where(k > ref - 50)[0]
    return int(f[a.max()]) if len(a) else 0


def clipping(p):
    """share of samples at |x| >= 0.999 at the file's own decode (no resampling)"""
    x = np.frombuffer(run(["ffmpeg", "-v", "error", "-nostdin", "-i", p, "-map", "0:a:0", "-f", "f32le", "-"], timeout=1800).stdout, np.float32)
    return float((np.abs(x) >= 0.999).mean()) if len(x) else 0.0


def measure(p, info):
    x = decode(p)
    return dict(bandwidth_hz=bandwidth(x), clip=round(clipping(p), 7), abr_ch=int((info.get("abr") or 0) / max(1, info.get("ch") or 1)), codec=info.get("codec"),
                sr=info.get("sr"), lufs=loudness(p))


def score(m):
    return m["bandwidth_hz"] / 1000.0 - 200 * m["clip"] + 0.002 * m["abr_ch"] / 1000.0


def not_worse(mp, ml):
    return mp["bandwidth_hz"] >= ml["bandwidth_hz"] - BW_TOL_HZ and mp["clip"] <= ml["clip"] + 1e-5 and mp["abr_ch"] >= 0.95 * ml["abr_ch"]


def better(mp, ml):
    """a real clarity upgrade (counted in the report)"""
    return not_worse(mp, ml) and (mp["bandwidth_hz"] >= ml["bandwidth_hz"] + UPGRADE_HZ or mp["clip"] + 1e-4 <= ml["clip"])




def settings(c):
    """the audio settings of an nma config dict (defaults off)"""
    return {k: c.get(k, v) for k, v in SETTINGS.items()}


def span_check(fl, fp, t0, dur, off, lowq=False):
    """The name fl over [t0, t0 + dur) against the provider fp placed at off (t_P = t_L + off, an estimate): fine offset by
    cross-correlation, then every non-silent WIN_S window must pass (per-window least-squares gain).  Normal: residual below
    0.9 x the common bandwidth <= SAME_MIX_DB.  lowq: below LOWQ_BAND_HZ <= SAME_MIX_DB and full band <= LOWQ_FULL_DB.
    -> dict(ok, why, off = refined offset, lag_ms, worst_db, windows, lowq_used)"""
    from scipy.signal import butter, sosfiltfilt
    x = decode(fl, t0, dur); ps = t0 + off; ys = max(0.0, ps - 0.3); y = decode(fp, ys, dur + 0.6 + max(0.0, ps - ys))
    a0, a1 = (int(5 * SR), int(35 * SR)) if len(x) > 40 * SR else (0, len(x))
    ml = int((abs(ps - ys) + 0.35) * SR)
    L = lag_ms(x[a0:a1], y[a0:a1 + ml], ml)                 # x[i] ~ y[i - L]
    if L is None: return dict(ok=False, why="too short to align")
    roff = ys - L / 1000 - t0                               # refined: provider time of name time 0
    Ls = int(round(L / 1000 * SR))
    if Ls > 0: x = x[Ls:]
    else: y = y[-Ls:]
    n = min(len(x), len(y)); x = x[:n].astype(np.float64); y = y[:n].astype(np.float64)
    bw = min(bandwidth(x.astype(np.float32)), bandwidth(y.astype(np.float32))) * 0.9

    def filt(fc):
        sos = butter(8, max(1000, min(fc, SR / 2 - 100)) / (SR / 2), output="sos"); return sosfiltfilt(sos, x), sosfiltfilt(sos, y)
    bands = [(filt(bw), SAME_MIX_DB)] if not lowq else [(filt(min(LOWQ_BAND_HZ, bw)), LOWQ_BAND_DB), (filt(bw), LOWQ_FULL_DB)]
    w = int(WIN_S * SR); worst = -999.0; judged = 0; fails = 0; first_bad = None
    for i in range(0, n - w // 2, w):
        ea0 = float(np.dot(bands[-1][0][0][i:i + w], bands[-1][0][0][i:i + w]))
        if 10 * np.log10(ea0 / max(1, min(w, n - i)) + 1e-20) < SILENT_DB: continue
        judged += 1; bad = False
        for bi, ((xf, yf), lim) in enumerate(bands):
            a = xf[i:i + w]; b = yf[i:i + w]; ea = float(np.dot(a, a)); g = float(np.dot(a, b) / max(float(np.dot(b, b)), 1e-20)); r = a - g * b
            d = 10 * np.log10(float(np.dot(r, r)) / max(ea, 1e-20) + 1e-20)
            if bi == 0: worst = max(worst, d)
            if d > lim: bad = True
        if bad:
            fails += 1; first_bad = first_bad if first_bad is not None else round(t0 + i / SR, 1)
    cover = (n + max(0, Ls)) / SR / max(dur, 1e-3)
    ok = judged > 0 and fails == 0 and cover >= 1 - COVER_TOL_S / max(dur, 1)
    return dict(ok=ok, why="" if ok else "%d of %d windows fail (worst %.1f dB, first at %s s)%s" % (fails, judged, worst, first_bad, "" if cover >= 0.99 else "; provider covers %.0f %%" % (100 * cover)),
                off=round(roff, 5), lag_ms=round((off - roff) * 1000, 2), worst_db=round(worst, 2), windows=judged, lowq_used=lowq)


def whole_track_check(fl, fp, adur, off, lowq=False):
    return span_check(fl, fp, 0.0, adur, off, lowq)


def ainfo(p):
    """first audio stream: codec, profile, sample rate, channels, first packet time, packet count, frame duration"""
    j = probe(p); a = [s for s in j.get("streams", []) if s["codec_type"] == "audio"]
    if not a: return None
    s = a[0]; k = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time", "-of", "json", p], text=True).stdout or "{}").get("packets", [])
    sr = int(s.get("sample_rate", 0) or 0)
    return dict(codec=s.get("codec_name"), profile=s.get("profile"), sr=sr, ch=int(s.get("channels", 0) or 0), p0=float(k[0]["pts_time"]) if k else 0.0, n=len(k),
                F=(int(s.get("frame_size", 1024) or 1024)) / max(sr, 1), fmt=j["format"]["format_name"])


def splice_grid(il, ip, t0, t1, off, adur):
    """own frames [k0, k1) of the name over name time [t0, t1) and the provider frame j0 for k0; -> (k0, k1, j0, grid error ms)
    or a refusal string.  Clean = same codec / profile / rate / channels, and the provider's frame grid within SPLICE_GRID_MS."""
    for f in ("codec", "profile", "sr", "ch"):
        if il[f] != ip[f]: return "not clean: %s %s vs %s" % (f, il[f], ip[f])
    if il["codec"] != "aac": return "not clean: codec %s (only AAC is spliced)" % il["codec"]
    if "mov" not in il["fmt"] or "mov" not in ip["fmt"]: return "not clean: container %s / %s" % (il["fmt"], ip["fmt"])
    F = il["F"]; p0, q0 = il["p0"], ip["p0"]
    k0 = 0 if t0 <= 0.1 else int(math.ceil((t0 - p0) / F - 1e-9)); k1 = il["n"] if t1 >= adur - 0.1 else int(math.floor((t1 - p0) / F + 1e-9))
    j = (p0 + k0 * F + off - q0) / F; j0 = int(round(j)); e = abs(j - j0) * F * 1000
    if e > SPLICE_GRID_MS: return "not clean: provider frames fall %.1f ms off the video's frame grid (> %.0f ms)" % (e, SPLICE_GRID_MS)
    if j0 < 0 or j0 + (k1 - k0) > ip["n"]: return "provider has no frames for the whole span"
    if k1 - k0 < SPLICE_MIN_S / F: return "span too short after cutting at frame boundaries"
    return k0, k1, j0, round(e, 2)


# ------------------------------------------------------------------ plan
def load_research(d):
    S = {}
    for l in open(os.path.join(d, "scan.jsonl")):
        r = json.loads(l); S[r["path"]] = r
    return S, json.load(open(os.path.join(d, "rank.json")))


def plan(research, sources, log=print, only=None, splice=False, lowq=False):
    """-> plan dict.  research: folder with scan.jsonl + rank.json (audiodedup.py); sources: roots the scan's paths are relative to.
    Whole-track candidates always; with splice also partial spans; with lowq also pairs that only pass the low-band check.
    Byte-identical files are one content (imgarc stores them once already).  Every member says how it passed (its review text)."""
    S, R = load_research(research); loc = {}
    for p, r in S.items():
        for root in sources:
            f = os.path.join(root, p)
            if (only is None or p in only) and os.path.isfile(f) and os.path.getsize(f) == r.get("size"):
                loc[p] = (root, f); break
    whole = {}; part = {}; probe_fail = 0; partial = collections.Counter(); partial_ex = []
    for r in R:
        if r["a"] not in loc or r["b"] not in loc: continue
        sm = r["same_mix_db"]
        if sm is None or sm > (LOWQ_PROBE_DB if lowq else SAME_MIX_DB): probe_fail += 1; continue
        weak = sm > SAME_MIX_DB
        hit = False
        for L, P, d in ((r["a"], r["b"], -r["offset_s"]), (r["b"], r["a"], r["offset_s"])):
            al, ap = S[L].get("adur") or 0, S[P].get("adur") or 0
            if d >= -COVER_TOL_S - 0.15 and d + al <= ap + COVER_TOL_S + 0.15:          # chromaprint offsets are 0.124 s steps: refined below
                whole.setdefault((L, P), (d, weak)); hit = True
            else:
                sp = [(s0 - (0 if L == r["a"] else r["offset_s"]), s1 - (0 if L == r["a"] else r["offset_s"])) for s0, s1, _ in r["spans"]]   # in L time
                part.setdefault((L, P), (d, weak, sp))
        if not hit:
            partial[r["tier"]] += 1
            if r["tier"] == "content": partial_ex.append(dict(a=r["a"], b=r["b"], shared_s=sum(s1 - s0 for s0, s1, _ in r["spans"]), adur=[S[r["a"]].get("adur"), S[r["b"]].get("adur")], best=r["best"],
                                                             bw=[r["ma"]["bandwidth_hz"], r["mb"]["bandwidth_hz"]]))
    paths = sorted({p for e in list(whole) + (list(part) if splice else []) for p in e}); fsha = {}
    log("audio plan (splice %s, lowq %s): %d located files, %d whole-track and %d partial candidate directions over %d files" % (
        "on" if splice else "off", "on" if lowq else "off", len(loc), len(whole), len(part) if splice else 0, len(paths)))
    for p in paths: fsha[p] = sha_file(loc[p][1])
    byc = collections.defaultdict(list)
    for p in sorted(fsha): byc[fsha[p]].append(p)
    meas = {}; infos = {}

    def M(c):
        if c not in meas:
            p = byc[c][0]; meas[c] = measure(loc[p][1], S[p]); meas[c]["ahash"] = ahash(loc[p][1])
        return meas[c]

    def I(c):
        if c not in infos: infos[c] = ainfo(loc[byc[c][0]][1])
        return infos[c]
    refused = []; ok = {}
    E = {}
    for (L, P), (d, weak) in sorted(whole.items()):
        if fsha[L] != fsha[P]: E.setdefault((fsha[L], fsha[P]), (L, P, d, weak))
    for (cl, cp), (L, P, d, weak) in sorted(E.items(), key=lambda kv: kv[1][:2]):
        ml, mp = M(cl), M(cp); al = S[L]["adur"]
        if ml["ahash"] == mp["ahash"] and abs(d) < 0.2:
            ok[(cl, cp)] = dict(mode="exact", offset_s=0.0, lag_ms=0.0, gain_db=0.0, worst_db=None, lowq=False,
                                passed="the audio packets are bit-identical to the provider's"); continue
        if not not_worse(mp, ml):
            refused.append(dict(name=L, provider=P, why="provider measures worse (bandwidth %d vs %d Hz, clip %.2g vs %.2g, %d vs %d bit/s per channel)" % (
                mp["bandwidth_hz"], ml["bandwidth_hz"], mp["clip"], ml["clip"], mp["abr_ch"], ml["abr_ch"]))); continue
        chk = whole_track_check(loc[L][1], loc[P][1], al, d)
        if not chk["ok"] and lowq:
            c2 = whole_track_check(loc[L][1], loc[P][1], al, d, lowq=True)
            if c2["ok"]: chk = c2
        if not chk["ok"]:
            refused.append(dict(name=L, provider=P, why="same-mix check over the whole track: " + chk["why"])); continue
        off = chk["off"]; ap = S[P]["adur"]
        if off < -COVER_TOL_S or off + al > ap + COVER_TOL_S:
            refused.append(dict(name=L, provider=P, why="provider track does not cover the whole track (needs %.2f..%.2f s of %.2f s)" % (off, off + al, ap))); continue
        lp = loudness(loc[P][1], max(0.0, off), al); g = round(ml["lufs"] - lp, 2) if lp is not None and ml["lufs"] is not None else None
        if g is None or abs(g) > GAIN_TOL_DB:
            refused.append(dict(name=L, provider=P, why="loudness differs by %s LU (> %.1f; a gain would need a re-encode)" % (g, GAIN_TOL_DB))); continue
        ok[(cl, cp)] = dict(mode="remux", offset_s=round(off, 4), lag_ms=chk["lag_ms"], gain_db=g, worst_db=chk["worst_db"], windows=chk["windows"], lowq=chk["lowq_used"],
                            passed="%s same-mix check passed in all %d windows of the whole track (worst %.1f dB); loudness %+.2f LU; provider bandwidth %d vs %d Hz" % (
                                "LOW-BAND" if chk["lowq_used"] else "normal", chk["windows"], chk["worst_db"], -g, mp["bandwidth_hz"], ml["bandwidth_hz"]))
    # whole-track assignment: best first; a content uses the best passing provider that is not itself a leecher
    order = sorted({c for e in ok for c in e}, key=lambda c: (score(M(c)), byc[c][0]), reverse=True)
    lee = {}; prov = set()
    for c in order:
        if c in prov: continue
        opts = [(score(M(cp)), byc[cp][0], cp) for (cl, cp) in ok if cl == c and cp not in lee]
        if opts:
            cp = max(opts)[2]; lee[c] = cp; prov.add(cp)
    # splices: contents that are neither whole leechers nor providers; spans from not-worse providers that are not leechers
    spl = {}
    if splice:
        PE = collections.defaultdict(list)
        for (L, P), (d, weak, sp) in sorted(part.items()):
            if fsha[L] != fsha[P]: PE[fsha[L]].append((fsha[P], L, P, d, sp))
        for c in sorted(PE, key=lambda c: (score(M(c)), byc[c][0]), reverse=True):
            if c in lee or c in prov: continue
            L = byc[c][0]; al = S[L]["adur"]; taken = []
            for cp, _, P, d, sp in sorted(PE[c], key=lambda z: (score(M(z[0])), z[2]), reverse=True):
                if cp in lee or cp in spl: continue
                ml, mp = M(c), M(cp)
                if not not_worse(mp, ml):
                    refused.append(dict(name=L, provider=P, why="splice: provider measures worse (bandwidth %d vs %d Hz)" % (mp["bandwidth_hz"], ml["bandwidth_hz"]))); continue
                for s0, s1 in sp:
                    t0 = max(0.0, s0 + (SPLICE_EDGE_S if s0 > 0.5 else -s0)); t1 = min(al, s1 + (al - s1 if s1 >= al - 4.5 else -SPLICE_EDGE_S))
                    if t1 - t0 < SPLICE_MIN_S or any(not (t1 <= a or t0 >= b) for a, b, *_ in taken): continue
                    chk = span_check(loc[L][1], loc[P][1], t0, t1 - t0, d)
                    if not chk["ok"] and lowq:
                        c2 = span_check(loc[L][1], loc[P][1], t0, t1 - t0, d, lowq=True)
                        if c2["ok"]: chk = c2
                    if not chk["ok"]:
                        refused.append(dict(name=L, provider=P, span=[round(t0, 2), round(t1, 2)], why="splice: same-mix check over the span: " + chk["why"])); continue
                    off = chk["off"]; gr = splice_grid(I(c), I(cp), t0, t1, off, al)
                    if isinstance(gr, str):
                        refused.append(dict(name=L, provider=P, span=[round(t0, 2), round(t1, 2)], why="splice: " + gr)); continue
                    k0, k1, j0, ge = gr; F = I(c)["F"]; a0 = I(c)["p0"] + k0 * F; a1 = I(c)["p0"] + k1 * F
                    lo, lp = loudness(loc[L][1], max(0.0, a0), a1 - a0), loudness(loc[P][1], max(0.0, a0 + off), a1 - a0)
                    g = None if lo is None or lp is None else round(lo - lp, 2)
                    if g is None or abs(g) > GAIN_TOL_DB:
                        refused.append(dict(name=L, provider=P, span=[round(t0, 2), round(t1, 2)], why="splice: loudness over the span differs by %s LU (> %.1f)" % (g, GAIN_TOL_DB))); continue
                    taken.append((a0, a1, dict(provider=P, provider_sha=cp, t0=round(a0, 4), t1=round(a1, 4), offset_s=round(off, 4), k0=k0, k1=k1, j0=j0, grid_ms=ge,
                                               gain_db=g, worst_db=chk["worst_db"], windows=chk["windows"], lowq=chk["lowq_used"],
                                               passed="%s same-mix check passed in all %d windows of %.1f-%.1f s (worst %.1f dB); loudness %+.2f LU; frame grid %.1f ms; provider bandwidth %d vs %d Hz" % (
                                                   "LOW-BAND" if chk["lowq_used"] else "normal", chk["windows"], max(0.0, a0), a1, chk["worst_db"], -g, ge, mp["bandwidth_hz"], ml["bandwidth_hz"]))))
            if taken:
                spl[c] = sorted(taken, key=lambda z: z[0])
                for _, _, s in taken: prov.add(s["provider_sha"])
    # members
    members = []
    for cp in sorted(prov, key=lambda c: byc[c][0]):
        for p in byc[cp]:
            members.append(dict(path=p, root=loc[p][0], sha=cp, mode="exact", provider_sha=cp, provider=byc[cp][0], offset_s=0.0, gain_db=0.0, own=True, review=False,
                                passed="the provider's own name (its own packets)"))
    for cl, cp in sorted(lee.items(), key=lambda kv: byc[kv[0]][0]):
        e = ok[(cl, cp)]
        for p in byc[cl]:
            members.append(dict(path=p, root=loc[p][0], sha=cl, provider_sha=cp, provider=byc[cp][0], own=False, measures=M(cl), provider_measures=M(cp),
                                upgrade=better(M(cp), M(cl)), review=bool(e["lowq"]), **e))
    for c, taken in sorted(spl.items(), key=lambda kv: byc[kv[0]][0]):
        sp = [s for _, _, s in taken]; lq = any(s["lowq"] for s in sp)
        for p in byc[c]:
            members.append(dict(path=p, root=loc[p][0], sha=c, mode="splice", own=False, spans=sp, lowq=lq, review=True, measures=M(c),
                                upgrade=any(better(M(s["provider_sha"]), M(c)) for s in sp), gain_db=max(abs(s["gain_db"]) for s in sp),
                                passed="; ".join("%.1f-%.1f s from %s: %s" % (max(0.0, s["t0"]), s["t1"], s["provider"], s["passed"]) for s in sp)))
    provs = {cp: dict(path=byc[cp][0], measures=M(cp)) for cp in prov}
    sv = 0; upg = 0; seen = set()
    for m in members:
        if m["own"] or m["sha"] in seen: continue
        seen.add(m["sha"]); upg += bool(m.get("upgrade")); ab = S[m["path"]].get("abytes") or 0
        sv += ab if m["mode"] != "splice" else int(ab * sum(s["t1"] - s["t0"] for s in m["spans"]) / max(S[m["path"]].get("adur") or 1, 1e-3))
    return dict(version=2, made=time.strftime("%Y-%m-%d %H:%M:%S"), ffmpeg=ffversion(), research=research, sources=list(sources),
                rules=dict(same_mix_db=SAME_MIX_DB, window_s=WIN_S, gain_tol_db=GAIN_TOL_DB, never_reencode=True, splice=splice, lowq=lowq,
                           splice_grid_ms=SPLICE_GRID_MS, lowq_band_hz=LOWQ_BAND_HZ, lowq_full_db=LOWQ_FULL_DB),
                providers=provs, members=members, refused=refused, probe_failed_pairs=probe_fail, partial_pairs=dict(partial), partial_content=partial_ex,
                summary=dict(providers=len(provs), names=len(members), leecher_contents=len(seen), whole_leechers=len(lee), splices=len(spl), saved_audio_bytes_est=sv,
                             upgraded_contents=upg, review_names=sum(m["review"] for m in members)))


def active(P, sets):
    """the plan's members that the current settings allow: excluded names, splices with audio_splice off and low-band matches with
    audio_lowq_match off keep their own audio; a provider's own names are kept only while another name uses that provider."""
    ex = set(sets["audio_exclude"]); out = []
    for m in P.get("members", []):
        if m["own"]: continue
        if m["path"] in ex: continue
        if m["mode"] == "splice" and not sets["audio_splice"]: continue
        if m.get("lowq") and not sets["audio_lowq_match"]: continue
        out.append(m)
    used = {m["provider_sha"] for m in out if m["mode"] != "splice"} | {s["provider_sha"] for m in out if m["mode"] == "splice" for s in m["spans"]}
    return [m for m in P.get("members", []) if m["own"] and m["sha"] in used and m["path"] not in ex] + out


# ------------------------------------------------------------------ ADTS (splice)
def adts_frames(b):
    """[(offset, length)] of the ADTS frames in b; raises if b is not a clean ADTS stream"""
    out = []; i = 0; n = len(b)
    while i < n:
        if i + 7 > n or b[i] != 0xFF or (b[i + 1] & 0xF6) != 0xF0: raise RuntimeError("not an ADTS stream at byte %d" % i)
        ln = ((b[i + 3] & 3) << 11) | (b[i + 4] << 3) | (b[i + 5] >> 5)
        if ln < 7 or i + ln > n: raise RuntimeError("bad ADTS frame length at byte %d" % i)
        out.append((i, ln)); i += ln
    return out


def adts_head(b):
    """the fixed header fields (profile, rate index, channels) of the first frame"""
    return (b[2] >> 6, (b[2] >> 2) & 15, ((b[2] & 1) << 2) | (b[3] >> 6))


def to_adts(src, out):
    r = run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src, "-map", "0:a:0", "-c", "copy", *FF, "-f", "adts", out])
    if r.returncode: raise RuntimeError("ADTS extract failed: %s" % r.stderr.decode(errors="replace")[-300:])
    return open(out, "rb").read()


# ------------------------------------------------------------------ store
class Store:
    """The audio area of an open archive (<plain>/audio)."""

    def __init__(self, plain, cache=None):
        self.plain = plain; self.root = os.path.join(plain, "audio"); self.cache = os.path.join(cache or os.path.join(plain, "cache"), "audio-built")
        self.maps = {}; self.load()

    def load(self):
        self.maps = {}; d = os.path.join(self.root, "map")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".json"):
                try:
                    m = json.load(open(os.path.join(d, f)))
                    if m.get("format") == "nms":
                        continue
                    self.maps[m["path"]] = m
                except (OSError, ValueError, KeyError):
                    pass
        return self

    def sig(self):
        d = os.path.join(self.root, "map")
        try:
            return tuple(sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(d)))
        except OSError:
            return ()

    def objpath(self, sha, ext):
        return os.path.join(self.root, "obj", sha[:2], "%s.%s" % (sha, ext))

    def mappath(self, path):
        return os.path.join(self.root, "map", hashlib.sha256(path.encode()).hexdigest()[:32] + ".json")

    def claims(self):
        return sorted(self.maps)

    def _tmp(self):
        d = os.path.join(self.root, "tmp"); os.makedirs(d, exist_ok=True)
        return tempfile.mkdtemp(dir=d)

    def put_obj(self, f, ext, cls):
        """move a finished temporary file into obj/ under its SHA-256 (kept if already there) -> (sha, size)"""
        h = sha_file(f); dst = self.objpath(h, ext); os.makedirs(os.path.dirname(dst), exist_ok=True); n = os.path.getsize(f)
        if os.path.exists(dst) and os.path.getsize(dst) == n:
            os.unlink(f)
        else:
            with open(f, "rb") as fh: os.fsync(fh.fileno())
            os.replace(f, dst)
        t = STAMP[cls]; os.utime(dst, (t, t))
        return h, n

    def _write_map(self, m):
        p = self.mappath(m["path"]); os.makedirs(os.path.dirname(p), exist_ok=True); t = p + ".tmp"
        with open(t, "w") as f:
            json.dump(m, f, indent=0, separators=(",", ":")); f.flush(); os.fsync(f.fileno())
        os.replace(t, p); self.maps[m["path"]] = m

    def drop_map(self, path):
        try:
            os.unlink(self.mappath(path))
        except FileNotFoundError:
            pass
        self.maps.pop(path, None)

    def m_objects(self, m):
        """the object file names a map needs"""
        o = ["%s.m4a" % s["sha"] for s in (m.get("providers") or [m.get("provider")]) if s]
        o.append("%s.%s" % (m["residual"]["sha"], "res" if m["mode"] == "exact" else "vid"))
        if m["mode"] == "splice": o.append("%s.adts" % m["own_adts"]["sha"])
        return o

    # ---------------------------------------------------- build
    def provider(self, src, td):
        out = os.path.join(td, "p.m4a")
        r = run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src, "-map", "0:a:0", "-c", "copy", "-map_metadata", "-1", *FF, "-f", "ipod", out])
        if r.returncode: raise RuntimeError("provider extract failed: %s" % r.stderr[-300:])
        pk = apackets(out); h, n = self.put_obj(out, "m4a", "provider")
        return dict(sha=h, size=n, packets=pk)

    def _mux(self, V, pin, A, m, out):
        mp = ["-map", "1:a:0", "-map", "0"] if m.get("afirst") else ["-map", "0", "-map", "1:a:0"]
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-copyts", "-i", V, "-copyts", *pin, "-i", A, *mp, "-c", "copy",
               "-map_metadata", "0", "-map_chapters", "0", *(["-video_track_timescale", str(m["vts"])] if m.get("vts") else []), *FF, "-f", m["fmt"], out]
        r = run(cmd)
        if r.returncode: raise RuntimeError("remux failed: %s" % r.stderr.decode(errors="replace")[-300:])

    def rebuild(self, m, out):
        """write the presented file of map m to out (no checks)"""
        if m["mode"] == "exact":
            P = self.objpath(m["provider"]["sha"], "m4a"); R = self.objpath(m["residual"]["sha"], "res"); holes = m["holes"]; pp = m["pp"]
            with open(R, "rb") as fr, open(P, "rb") as fp, open(out, "wb") as fo:
                cur = 0
                for (pos, sz), (ppos, psz) in zip(holes, pp):
                    n = pos - cur
                    while n > 0:
                        b = fr.read(min(n, 1 << 22))
                        if not b: raise RuntimeError("residual too short")
                        fo.write(b); n -= len(b)
                    fp.seek(ppos); fo.write(fp.read(psz)); cur = pos + sz
                shutil.copyfileobj(fr, fo, 1 << 22)
            return
        V = self.objpath(m["residual"]["sha"], "vid")
        if m["mode"] == "remux" and not m.get("frames"):
            off = m["offset_s"]; P = self.objpath(m["provider"]["sha"], "m4a")
            # off > 0: seek to the packet holding off and shift it back by off (copyts keeps the packet's own time; the < 1 frame
            # before off is hidden by the mp4 edit list); off < 0: the provider starts later, delayed by -off
            pin = (["-ss", "%.6f" % off, "-itsoffset", "%.6f" % -off] if off > 0 else ["-itsoffset", "%.6f" % -off] if off < 0 else []) + ["-t", "%.6f" % m["adur"]]
            self._mux(V, pin, P, m, out); return
        # splice: own kept frames + provider frames, frame by frame, as one ADTS stream placed at the own track's first packet time
        td = tempfile.mkdtemp(dir=os.path.dirname(out) or ".")
        try:
            own = open(self.objpath(m["own_adts"]["sha"], "adts"), "rb").read() if m.get("own_adts") else b""; of = adts_frames(own); pa = {}
            for s in m["providers"]:
                pa[s["sha"]] = to_adts(self.objpath(s["sha"], "m4a"), os.path.join(td, s["sha"][:8] + ".aac"))
            pf = {k: adts_frames(v) for k, v in pa.items()}
            buf = bytearray()
            for seg in m["segments"]:
                if seg[0] == "own":
                    for o, ln in of[seg[1]:seg[2]]: buf += own[o:o + ln]
                else:
                    b = pa[seg[1]]
                    for o, ln in pf[seg[1]][seg[2]:seg[3]]: buf += b[o:o + ln]
            A = os.path.join(td, "full.aac")
            with open(A, "wb") as f: f.write(buf)
            p0 = m["p0"]
            self._mux(V, (["-itsoffset", "%.6f" % p0] if p0 else []) + ["-f", "aac"], A, m, out)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def build_member(self, mem, provs, write=True):
        """objects + map for one plan member, checked; write=False: build in this store's tmp only (the review).  -> map dict"""
        src = os.path.join(mem["root"], mem["path"]); st = os.stat(src); td = self._tmp()
        try:
            j = probe(src); fmt = j["format"]["format_name"]; a = [s for s in j["streams"] if s["codec_type"] == "audio"]
            adur = float(a[0].get("duration") or j["format"]["duration"])
            m = dict(v=2, path=mem["path"], mode=mem["mode"], offset_s=mem.get("offset_s", 0.0), gain_db=mem.get("gain_db", 0.0), adur=adur,
                     src=dict(sz=st.st_size, mt=st.st_mtime_ns, mo=st.st_mode & 0o7777, sh=mem["sha"]), ffmpeg=ffversion(), made=int(time.time()), lowq=bool(mem.get("lowq")))
            ofmt = "mov" if src.lower().endswith(".mov") else "mp4"
            if mem["mode"] != "splice":
                prov = provs[mem["provider_sha"]]
                m.update(provider=dict(sha=prov["sha"], size=prov["size"], src_sha=mem["provider_sha"]), start_s=round(max(0.0, m["offset_s"]), 6), end_s=round(m["offset_s"] + adur, 6))
            if mem["mode"] == "exact":
                if "mov" not in fmt: raise RuntimeError("exact mode needs an mp4/mov file, not %s" % fmt)
                holes = apackets(src); pp = prov["packets"]
                if len(holes) != len(pp): raise RuntimeError("packet count %d differs from the provider's %d" % (len(holes), len(pp)))
                if any(h[1] != q[1] for h, q in zip(holes, pp)): raise RuntimeError("packet sizes differ from the provider's")
                pair = sorted(zip(holes, pp)); holes = [h for h, _ in pair]; pp = [q for _, q in pair]     # packet i <-> provider packet i, in file order
                res = os.path.join(td, "r.res"); cur = 0
                with open(src, "rb") as fi, open(res, "wb") as fo:
                    for pos, sz in holes:
                        if pos < cur: raise RuntimeError("overlapping packets")
                        fo.write(fi.read(pos - cur)); fi.seek(sz, 1); cur = pos + sz
                    shutil.copyfileobj(fi, fo, 1 << 22)
                h, n = self.put_obj(res, "res", "leecher")
                m.update(residual=dict(sha=h, size=n), holes=holes, pp=pp, fmt=None, len=st.st_size, sha=mem["sha"])
            else:
                vs = [s for s in j["streams"] if s["codec_type"] == "video"]; vts = int(vs[0]["time_base"].split("/")[1]) if vs else None
                m.update(vts=vts, afirst=bool(vs) and a[0]["index"] < vs[0]["index"])
                vid = os.path.join(td, "r.vid")
                r = run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-copyts", "-i", src, "-map", "0", "-map", "-0:a", "-c", "copy", "-map_metadata", "0", "-map_chapters", "0",
                         *(["-video_track_timescale", str(vts)] if vts else []), *FF, "-f", ofmt, vid])
                if r.returncode: raise RuntimeError("residual remux failed: %s" % r.stderr.decode(errors="replace")[-300:])
                h, n = self.put_obj(vid, "vid", "leecher"); m.update(residual=dict(sha=h, size=n), fmt=ofmt)
            if mem["mode"] == "remux":                     # frame-exact: the provider's frames [j0, j0 + n) placed where frame j0 belongs
                il, ip = ainfo(src), ainfo(self.objpath(prov["sha"], "m4a"))
                if il["codec"] == ip["codec"] == "aac":
                    off = m["offset_s"]; F = ip["F"]; j0 = max(0, int(round((il["p0"] + off - ip["p0"]) / F))); n = min(il["n"], ip["n"] - j0)
                    m.update(frames=True, segments=[["prov", prov["sha"], j0, j0 + n]], providers=[dict(sha=prov["sha"], size=prov["size"], src_sha=mem["provider_sha"])],
                             p0=round(ip["p0"] + j0 * F - off, 6))
            if mem["mode"] == "splice":
                il = ainfo(src); own = to_adts(src, os.path.join(td, "own.aac")); of = adts_frames(own)
                if len(of) != il["n"]: raise RuntimeError("ADTS has %d frames, the track %d packets" % (len(of), il["n"]))
                keep = bytearray(); segs = []; cur = 0; kept = 0; pl = []
                for s in mem["spans"]:
                    prov = provs[s["provider_sha"]]; pb = to_adts(self.objpath(prov["sha"], "m4a"), os.path.join(td, "p.aac")); pfr = adts_frames(pb)
                    if adts_head(pb) != adts_head(own): raise RuntimeError("not clean: the provider's AAC header differs (profile / rate / channels)")
                    if s["j0"] + s["k1"] - s["k0"] > len(pfr): raise RuntimeError("provider has too few frames")
                    if s["k0"] > cur:
                        for o, ln in of[cur:s["k0"]]: keep += own[o:o + ln]
                        segs.append(["own", kept, kept + s["k0"] - cur]); kept += s["k0"] - cur
                    segs.append(["prov", prov["sha"], s["j0"], s["j0"] + s["k1"] - s["k0"]]); cur = s["k1"]
                    if prov["sha"] not in [x["sha"] for x in pl]: pl.append(dict(sha=prov["sha"], size=prov["size"], src_sha=s["provider_sha"]))
                if cur < len(of):
                    for o, ln in of[cur:]: keep += own[o:o + ln]
                    segs.append(["own", kept, kept + len(of) - cur]); kept += len(of) - cur
                ka = os.path.join(td, "k.adts")
                with open(ka, "wb") as f: f.write(keep)
                h, n = self.put_obj(ka, "adts", "leecher")
                m.update(own_adts=dict(sha=h, size=n), providers=pl, segments=segs, p0=il["p0"], spans=[{k: s[k] for k in ("provider", "t0", "t1", "offset_s", "k0", "k1", "j0", "grid_ms", "gain_db", "lowq")} for s in mem["spans"]])
            out = os.path.join(td, "out"); self.rebuild(m, out)
            if mem["mode"] != "exact":
                m["len"] = os.path.getsize(out); m["sha"] = sha_file(out)
                o2 = os.path.join(td, "out2"); self.rebuild(m, o2)
                if sha_file(o2) != m["sha"]: raise RuntimeError("the rebuild is not reproducible (two rebuilds differ)")
            m["check"] = check(src, out, m, mem)
            if not m["check"]["ok"]: raise RuntimeError("check failed: %s" % m["check"]["why"])
            if write:
                self._write_map(m)
            else:
                keep_to = os.path.join(self.root, "preview"); os.makedirs(keep_to, exist_ok=True); m["preview_file"] = os.path.join(keep_to, m["sha"] + "." + (ofmt))
                os.replace(out, m["preview_file"])
            return m
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def apply(self, P, sets, log=print, prune=False):
        """Bring the audio area in line with plan P under the settings: build what is missing or stale, drop maps the plan or the
        settings no longer allow (their names go back to imgarc at the next pack) or whose source changed.
        -> (claimed names, failed [(path, why)], dropped names)"""
        want = {m["path"]: m for m in active(P, sets)}; failed = []; dropped = []
        for p in list(self.maps):
            m = self.maps[p]
            if p not in want:
                self.drop_map(p); dropped.append(p); continue
            src = os.path.join(want[p]["root"], p)
            try:
                st = os.stat(src)
            except FileNotFoundError:
                if prune: self.drop_map(p); dropped.append(p)
                want.pop(p); continue                      # source gone: the name stays as stored unless --prune
            if (st.st_size, st.st_mtime_ns) != (m["src"]["sz"], m["src"]["mt"]):
                self.drop_map(p); dropped.append(p); log("audio: %s changed since it was mapped; it goes back to imgarc (re-run nma audio plan)" % p); want.pop(p)
        provs = {}; ffv = ffversion()
        for p, mem in sorted(want.items(), key=lambda kv: (not kv[1]["own"], kv[0])):
            m = self.maps.get(p)
            if m and same_entry(m, mem, ffv) and all(os.path.exists(os.path.join(self.root, "obj", o[:2], o)) for o in self.m_objects(m)):
                continue                                   # built from this plan entry already
            src = os.path.join(mem["root"], p)
            if not os.path.isfile(src):
                failed.append((p, "source missing")); continue
            try:
                self.need_providers(P, mem, provs)
                if sha_file(src) != mem["sha"]: raise RuntimeError("source changed since the plan")
                m = self.build_member(mem, provs)
                log("audio: %-6s %s (%s)" % (m["mode"], p, m["check"]["summary"]))
            except Exception as e:                         # noqa: BLE001 - a failed name simply stays an ordinary imgarc name
                failed.append((p, str(e)[:300])); self.drop_map(p); log("audio: FAILED %s: %s (it stays an ordinary name)" % (p, str(e)[:300]))
        shutil.rmtree(os.path.join(self.root, "tmp"), ignore_errors=True)
        return self.claims(), failed, dropped

    def need_providers(self, P, mem, provs):
        shas = [mem["provider_sha"]] if mem["mode"] != "splice" else [s["provider_sha"] for s in mem["spans"]]
        for cp in shas:
            if cp in provs: continue
            pv = P["providers"][cp]; root = next((m["root"] for m in P["members"] if m["sha"] == cp), mem["root"])
            psrc = os.path.join(root, pv["path"])
            if sha_file(psrc) != cp: raise RuntimeError("provider source %s changed since the plan" % pv["path"])
            provs[cp] = self.provider(psrc, self._tmp())

    def gc(self):
        """Remove unreferenced audio objects across ALL audio/map/*.json descriptors (legacy + NMS).
        Refuses to delete anything if any map file is unreadable (fail-closed)."""
        ref = set()
        # 1. All loaded legacy audio maps
        for m in self.maps.values():
            ref.update(self.m_objects(m))
        # 2. Also scan ALL map files on disk (including format='nms' & transitive ref_obj_sha!)
        map_dir = os.path.join(self.root, "map")
        if os.path.isdir(map_dir):
            for fn in sorted(os.listdir(map_dir)):
                if not fn.endswith(".json"):
                    continue
                mp = os.path.join(map_dir, fn)
                try:
                    with open(mp, "r", encoding="utf-8") as fh:
                        m = json.load(fh)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"audio gc refused: unreadable map {fn}: {exc}") from exc
                if m.get("format") == "nms":
                    am = m.get("audio_mode")
                    oext = m.get("obj_ext") or (
                        "nms3" if am in ("nms3", "nms3_ref") else ("nms" if am == "nms_loop" else "flac")
                    )
                    if m.get("obj_sha"):
                        ref.add(f"{m['obj_sha']}.{oext}")
                    if m.get("ref_obj_sha"):
                        rext = m.get("ref_obj_ext") or "flac"
                        ref.add(f"{m['ref_obj_sha']}.{rext}")
                else:
                    ref.update(self.m_objects(m))
        freed = 0
        d = os.path.join(self.root, "obj")
        if not os.path.isdir(d):
            return 0
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f not in ref:
                    q = os.path.join(dp, f)
                    freed += os.path.getsize(q)
                    os.unlink(q)
        return freed

    def objects(self):
        """[(file, class, size)] of every object file present"""
        out = []; d = os.path.join(self.root, "obj")
        for dp, _, fs in os.walk(d):
            for f in fs:
                out.append((os.path.join(dp, f), "provider" if f.endswith(".m4a") else "leecher", os.path.getsize(os.path.join(dp, f))))
        return out

    # ---------------------------------------------------- read
    def built(self, path):
        """the presented file of an audio-mapped name, rebuilt into the cache and checked against the recorded SHA-256 -> local path"""
        m = self.maps[path]; f = os.path.join(self.cache, m["sha"][:2], m["sha"])
        if os.path.exists(f) and os.path.getsize(f) == m["len"]:
            os.utime(f); return f
        os.makedirs(os.path.dirname(f), exist_ok=True); t = f + ".%d.tmp" % os.getpid()
        self.rebuild(m, t)
        if os.path.getsize(t) != m["len"] or sha_file(t) != m["sha"]:
            os.unlink(t)
            raise RuntimeError("%s: the rebuilt file is not the one recorded at build (%s then, %s now); run  nma audio apply  again" % (path, m["ffmpeg"], ffversion()))
        os.replace(t, f); self._trim()
        return f

    def _trim(self, cap=4 << 30):
        fs = []
        for dp, _, names in os.walk(self.cache):
            for n in names:
                q = os.path.join(dp, n); s = os.stat(q); fs.append((s.st_mtime, s.st_size, q))
        tot = sum(x[1] for x in fs)
        for _, sz, q in sorted(fs):
            if tot <= cap: break
            os.unlink(q); tot -= sz

    def read(self, path, offset, size):
        with open(self.built(path), "rb") as f:
            f.seek(offset); return f.read(size)

    def stat(self, path):
        m = self.maps[path]
        return dict(size=m["len"], mtime_ns=m["src"]["mt"], mode=m["src"]["mo"], stored_bytes=m["residual"]["size"])


def same_entry(m, mem, ffv):
    if m["mode"] != mem["mode"] or m["src"]["sh"] != mem["sha"] or (m["mode"] != "exact" and m.get("ffmpeg") != ffv): return False
    if m["mode"] == "splice":
        return [(s["t0"], s["t1"], s["k0"], s["j0"]) for s in m["spans"]] == [(s["t0"], s["t1"], s["k0"], s["j0"]) for s in mem["spans"]] and \
            [x["src_sha"] for x in m["providers"]] == list(dict.fromkeys(s["provider_sha"] for s in mem["spans"]))
    return m["provider"].get("src_sha") == mem["provider_sha"] and abs(m["offset_s"] - mem["offset_s"]) < 1e-6


def check(orig, out, m, mem=None):
    """the rebuilt file against the original: plays (ffprobe), durations, video untouched, audio placement, loudness; for a
    splice also placement and loudness over every substituted span and over the own parts."""
    r = dict(ok=False, why="")
    if m["mode"] == "exact":
        same = sha_file(out) == m["src"]["sh"]
        r.update(ok=same, why="" if same else "rebuilt bytes differ from the original", summary="byte-identical to the original" if same else "DIFFERS")
        return r
    jo, jr = probe(orig), probe(out)
    if not jr.get("streams"): r["why"] = "ffprobe cannot read the rebuilt file"; return r
    do, dr = float(jo["format"]["duration"]), float(jr["format"]["duration"])
    so = {s["codec_type"]: s for s in jo["streams"]}; sr = {s["codec_type"]: s for s in jr["streams"]}
    ad = abs(float(so["audio"].get("duration", 0)) - float(sr["audio"].get("duration", 0)))
    vsame = stream_hash(orig, "v") == stream_hash(out, "v") if "video" in so else True
    errs = []; parts = []
    spans = [(s["t0"], s["t1"]) for s in m.get("spans", [])] if m["mode"] == "splice" else [(0.0, m["adur"])]
    if m["mode"] == "splice":                              # own parts too (between and around the spans)
        edges = [0.0] + [x for s in spans for x in s] + [m["adur"]]
        spans = spans + [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 3.0]
    lags = []; dls = []
    for a, b in spans:
        t0 = a + min(1.0, (b - a) / 4); dur = min(20.0, b - t0 - 0.3)
        if dur < 2: continue
        lg = lag_ms(decode(orig, t0, dur), decode(out, t0, dur)); lags.append(lg)
        if b - a >= 3:
            l1, l2 = loudness(orig, a, b - a), loudness(out, a, b - a)
            dls.append(None if l1 is None or l2 is None else round(l2 - l1, 2))
    lo, lr = loudness(orig), loudness(out)
    dl = None if lo is None or lr is None else round(lr - lo, 2)
    if abs(do - dr) > DUR_TOL_S: errs.append("duration %.3f vs %.3f" % (dr, do))
    if ad > DUR_TOL_S: errs.append("audio duration off by %.3f s" % ad)
    if not vsame: errs.append("video packets differ")
    if not lags or any(x is None or abs(x) > LAG_TOL_MS for x in lags): errs.append("audio placement off: %s ms" % lags)
    if dl is None or abs(dl) > GAIN_TOL_DB: errs.append("loudness off by %s LU" % dl)
    if any(x is None or abs(x) > GAIN_TOL_DB for x in dls): errs.append("loudness of a part off: %s LU" % dls)
    if len(jr["streams"]) != len(jo["streams"]): errs.append("%d streams, the original has %d" % (len(jr["streams"]), len(jo["streams"])))
    r.update(ok=not errs, why="; ".join(errs), duration_s=[do, dr], audio_dur_diff_s=round(ad, 4), video_identical=vsame, lag_ms=lags, lufs=[lo, lr], d_lufs=dl, d_lufs_parts=dls,
             summary="plays; duration %.2f s (orig %.2f); video identical %s; audio lag %s ms; loudness %+.2f LU%s" % (
                 dr, do, vsame, "/".join("%.1f" % x for x in lags if x is not None), dl or 0, "; parts %s LU" % dls if m["mode"] == "splice" else ""))
    return r


# ------------------------------------------------------------------ review (preflight for splice / low-quality matches)
def review_items(P, sets):
    return [m for m in active(P, sets) if m["review"]]


def fingerprint(items):
    k = [(m["path"], m["sha"], m["mode"], [(s["provider_sha"], s["t0"], s["t1"]) for s in m.get("spans", [])], m.get("provider_sha"), m.get("offset_s")) for m in items]
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:32]


def clip(src, t0, dur, out):
    """a lossless listening clip (FLAC, playable in VLC / mpv) of src's audio over [t0, t0 + dur)"""
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", "%.3f" % max(0.0, t0), "-t", "%.3f" % dur, "-i", src, "-map", "0:a:0", "-c:a", "flac", out], timeout=600)


def review(st, P, sets, folder, clips=True, log=print):
    """build every name that needs review in a scratch area (nothing is written to the archive), check it, cut listening clips
    (original vs archive) of every substituted span and seam, and write folder/review.json + README.txt.  -> review dict"""
    items = review_items(P, sets); shutil.rmtree(folder, ignore_errors=True); os.makedirs(folder, exist_ok=True)
    scratch = Store(tempfile.mkdtemp(dir=os.path.dirname(folder.rstrip("/"))))
    out = []; n = 0
    try:
        for m in items:
            e = dict(path=m["path"], mode=m["mode"], low_quality_match=bool(m.get("lowq")), passed=m["passed"], upgrade=bool(m.get("upgrade")),
                     what=("its soundtrack is replaced by %s's (whole track, %+.3f s)" % (m["provider"], m["offset_s"])) if m["mode"] != "splice" else
                     "parts of its soundtrack are replaced: " + "; ".join("%.2f-%.2f s from %s" % (max(0.0, s["t0"]), s["t1"], s["provider"]) for s in m["spans"]),
                     spans=[dict(source=s["provider"], start_s=s["t0"], end_s=s["t1"], source_offset_s=s["offset_s"], frame_grid_ms=s["grid_ms"], gain_db=s["gain_db"], passed=s["passed"]) for s in m.get("spans", [])]
                     if m["mode"] == "splice" else [dict(source=m["provider"], start_s=0.0, end_s=None, source_offset_s=m["offset_s"], gain_db=m["gain_db"], passed=m["passed"])],
                     clips=[], check=None, error=None)
            try:
                provs = {}; scratch.need_providers(P, m, provs); mm = scratch.build_member(m, provs, write=False)
                e["check"] = mm["check"]["summary"]; f = mm["preview_file"]
                if clips:
                    marks = []
                    if m["mode"] == "splice":
                        for s in m["spans"]:
                            if s["t0"] > 0.5: marks.append(("seam in", s["t0"] - 3))
                            marks.append(("middle", (s["t0"] + s["t1"]) / 2 - 3))
                            if s["t1"] < mm["adur"] - 0.5: marks.append(("seam out", s["t1"] - 3))
                    else:
                        marks.append(("middle", mm["adur"] / 2 - 3))
                    for what, t in marks:
                        n += 1; base = "%03d" % n; src = os.path.join(m["root"], m["path"])
                        a, b = os.path.join(folder, base + "_A_original.flac"), os.path.join(folder, base + "_B_archive.flac")
                        clip(src, t, 6.0, a); clip(f, t, 6.0, b)
                        e["clips"].append(dict(n=base, at_s=round(max(0.0, t), 2), what=what, original=os.path.basename(a), archive=os.path.basename(b)))
                os.unlink(f)
            except Exception as ex:                       # noqa: BLE001
                e["error"] = str(ex)[:300]
            out.append(e); log("review: %s  %s%s" % (m["path"], e["what"], "  ERROR " + e["error"] if e["error"] else ""))
    finally:
        shutil.rmtree(scratch.plain, ignore_errors=True)
    R = dict(made=time.strftime("%Y-%m-%d %H:%M:%S"), fingerprint=fingerprint(items), settings=sets,
             warnings=([SPLICE_WARNING] if sets["audio_splice"] else []) + ([LOWQ_WARNING] if sets["audio_lowq_match"] else []),
             folder=folder, items=out, excluded=list(sets["audio_exclude"]),
             how_to=["listen: each NNN_A_original.flac (the Vault file) against NNN_B_archive.flac (what the archive will play)",
                     "exclude one file:  nma audio exclude PATH   (it keeps its own audio; run nma audio review again)",
                     "switch off:  nma audio set splice=off  /  nma audio set lowq=off",
                     "confirm:  nma audio review --confirm   (or nma build / update --yes)"])
    with open(os.path.join(folder, "review.json"), "w") as f: json.dump(R, f, indent=1)
    with open(os.path.join(folder, "README.txt"), "w") as f: f.write(review_text(R))
    return R


def review_text(R):
    L = ["AUDIO REVIEW %s: %d names would change (fingerprint %s)" % (R["made"], len(R["items"]), R["fingerprint"])] + ["WARNING: " + w for w in R["warnings"]]
    for i, e in enumerate(R["items"], 1):
        L.append("%3d. %s%s\n     %s\n     passed: %s\n     check: %s" % (i, e["path"], "  [LOW-QUALITY MATCH]" if e["low_quality_match"] else "", e["what"], e["passed"], e["check"] or "FAILED: %s" % e["error"]))
        for c in e["clips"]: L.append("     clip %s at %.1f s (%s): %s vs %s" % (c["n"], c["at_s"], c["what"], c["original"], c["archive"]))
    if R["excluded"]: L.append("excluded (keep their own audio): " + ", ".join(R["excluded"]))
    L += R["how_to"]
    return "\n".join(L) + "\n"


def status(st, P=None, sets=None):
    objs = st.objects(); by = collections.Counter(); n = collections.Counter()
    for _, c, s in objs: by[c] += s; n[c] += 1
    modes = collections.Counter(m["mode"] for m in st.maps.values())
    lines = ["audio maps: %d names (%s)" % (len(st.maps), ", ".join("%d %s" % (v, k) for k, v in sorted(modes.items())) or "none"),
             "objects: %d providers %.1f MB, %d residuals / own frames %.1f MB" % (n["provider"], by["provider"] / 1e6, n["leecher"], by["leecher"] / 1e6)]
    seen = {}
    for m in st.maps.values(): seen[m["src"]["sh"]] = m["src"]["sz"]
    before = sum(seen.values()); after = by["provider"] + by["leecher"]
    lines.append("these names' distinct contents: %.1f MB as whole files, %.1f MB in the audio stage: saves %.2f MB" % (before / 1e6, after / 1e6, (before - after) / 1e6))
    if sets: lines.append("settings: splice %s, low-quality matching %s, %d excluded" % ("on" if sets["audio_splice"] else "off", "on" if sets["audio_lowq_match"] else "off", len(sets["audio_exclude"])))
    if P:
        s = P["summary"]; lines.append("plan %s: %d providers, %d names, %d contents use another copy (%d whole, %d spliced), %d get a better soundtrack, %d need review; %d refused" % (
            P["made"], s["providers"], s["names"], s["leecher_contents"], s["whole_leechers"], s["splices"], s["upgraded_contents"], s["review_names"], len(P["refused"])))
    return "\n".join(lines)
