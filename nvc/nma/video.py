"""VIDEO & DELTA-DEDUP STAGE of nma (Neural Media Archive).

Provides three capabilities under <plain>/video/ (inside the encrypted store,
syncable via Syncthing with hash-named immutable objects):

1. NVBV (Neural Video Block Volume) — a single immutable, seekable container per
   coded video holding:
     * magic header + JSON metadata (dimensions, fps, blk row/struct/step,
       shared model id/sha, external cross-file provider refs, audio meta)
     * random-access frame index (byte offset, size, display index, keyframe/show flags)
     * concatenated bit-exact `.blk` frame streams
     * optional stream-copied original audio track (never re-encoded)
   One file per video avoids syncing thousands of tiny frame files and enables
   instant GOP seeking for both desktop FUSE and future DroidFS NMA playback.

2. Exact Packet-Level Video Dedup (remux twins) — videos whose coded video
   packets are identical in different containers (e.g. .mp4 vs -Fixed.mp4 / .mov)
   store the coded video stream ONCE (provider) and rebuild cleanly by stream copy
   (zero re-encoding, identical video framemd5).

3. Variant-Pair Scanner — fast low-resolution thumbnail fingerprinting (32x18
   luma every 2 s, same-folder bias matching the Vault's measured variant-pair
   structure: -mus / -NM / -fixed / OLD / Pop / Opaque) that identifies provider ->
   leecher pairs for cross-file reference coding (refstore LOAD_FILE).
"""
import collections
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import numpy as np

NVBV_MAGIC = b"NVBV0001"
NVBV_MAGIC_V2 = b"NVBV0002"              # Compact varint index: (payload_len << 3 | flags), disp_idx; contiguous payloads
NVBV_HEAD = struct.Struct("<8sIQ")       # magic, meta_json_len, frame_count
NVBV_IDX = struct.Struct("<QIIBBH")      # payload_off, payload_len, disp_idx, flags, reserved, reserved2
NVBV_FLAG_KEY = 1
NVBV_FLAG_SHOW = 2
NVBV_FLAG_XREF = 4


def _put_uvarint(n: int) -> bytes:
    if not 0 <= n < (1 << 35):
        raise ValueError(f"NVBV varint out of range: {n}")
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _read_uvarint_stream(f, limit: int) -> int:
    n = 0
    for shift in range(0, 35, 7):
        b = f.read(1)
        if not b:
            raise ValueError("NVBV compact index truncated")
        v = b[0]
        n |= (v & 127) << shift
        if v < 128:
            if n > limit or (shift > 0 and v == 0):
                raise ValueError("invalid NVBV compact varint")
            return n
    raise ValueError("NVBV compact varint overflow")

STAMP = {
    "provider": 946684800,               # 2000-01-01 UTC
    "cargo": 946684800 + 86400,          # 2000-01-02 UTC
    "standalone": 946684800 + 2 * 86400, # 2000-01-03 UTC
    "leecher": 946684800 + 3 * 86400,    # 2000-01-04 UTC
}

FF_EXACT = ["-fflags", "+bitexact", "-flags", "+bitexact"]
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def _move_atomic(src, dst):
    """Move src -> dst safely even across mountpoints (e.g. local cache -> gocryptfs FUSE)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        tmp = f"{dst}.{os.getpid()}.tmp"
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while True:
                buf = fin.read(1 << 20)
                if not buf:
                    break
                fout.write(buf)
            fout.flush()
            os.fsync(fout.fileno())
        os.unlink(src)
        os.replace(tmp, dst)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _run(cmd, timeout=1800):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def ffprobe_info(path):
    r = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {r.stderr.decode(errors='replace')[:300]}")
    return json.loads(r.stdout.decode("utf-8") or "{}")


def video_stream_packet_hash(path):
    """SHA-256 over the raw coded packets of the primary video stream (container-agnostic)."""
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"])
    if r.returncode != 0:
        return None
    out = r.stdout.decode("utf-8", errors="replace").strip()
    if out.startswith("SHA256="):
        return out.split("=", 1)[1].strip()
    return None


def audio_stream_packet_hash(path):
    """SHA-256 over the raw coded packets of the primary audio stream, or None if no audio."""
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"])
    if r.returncode != 0:
        return None
    out = r.stdout.decode("utf-8", errors="replace").strip()
    if out.startswith("SHA256="):
        return out.split("=", 1)[1].strip()
    return None


def bundle_key(path):
    """Only alias remuxes with matching primary video, audio and packet timing.

    A video-only hash is useful for finding variants, but cannot identify a
    whole NVBV: its soundtrack is embedded. Include extradata and timebases.
    """
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", path,
           "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-fflags", "+bitexact",
           "-f", "framehash", "-hash", "sha256", "-"]
    digest = hashlib.sha256()
    has_video = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        for line in proc.stdout:
            has_video |= line.startswith(b"0,")
            digest.update(line)
    if proc.returncode or not has_video:
        return "file:" + sha256_file(path)
    return "av:" + digest.hexdigest()


def stream_framemd5(path, sel="v:0"):
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:" + sel, "-c", "copy", "-f", "framemd5", "-"])
    if r.returncode != 0:
        return None
    return r.stdout.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ NVBV seekable container
def write_nvbv(out_path, meta, frames, audio_bytes=b"", compact=False):
    """Write a seekable NVBV container atomically.

    frames: sequence of dicts {'data': bytes, 'disp': int, 'key': bool, 'show': bool, 'xref': bool}
    meta: dict (augmented with audio_off, audio_len, keyframes, total_payload_bytes)
    compact: if True, write NVBV0002 varint index (82% smaller index, contiguous payloads, identical media).
    """
    m = dict(meta)
    n = len(frames)
    keyframes = [i for i, fr in enumerate(frames) if fr.get("key")]
    m["keyframes"] = keyframes
    m["frame_count"] = n
    m["audio_len"] = len(audio_bytes)
    meta_bytes = json.dumps(m, sort_keys=True, separators=(",", ":")).encode("utf-8")

    header_len = NVBV_HEAD.size + len(meta_bytes)
    idx_chunks = []
    if compact:
        magic_out = NVBV_MAGIC_V2
        for fr in frames:
            d = fr["data"]
            flags = (
                (NVBV_FLAG_KEY if fr.get("key") else 0)
                | (NVBV_FLAG_SHOW if fr.get("show", True) else 0)
                | (NVBV_FLAG_XREF if fr.get("xref") else 0)
            )
            idx_chunks.append(_put_uvarint((len(d) << 3) | flags) + _put_uvarint(int(fr.get("disp", 0))))
    else:
        magic_out = NVBV_MAGIC
        cur = header_len + n * NVBV_IDX.size
        for fr in frames:
            d = fr["data"]
            flags = (
                (NVBV_FLAG_KEY if fr.get("key") else 0)
                | (NVBV_FLAG_SHOW if fr.get("show", True) else 0)
                | (NVBV_FLAG_XREF if fr.get("xref") else 0)
            )
            idx_chunks.append(NVBV_IDX.pack(cur, len(d), int(fr.get("disp", 0)), flags, 0, 0))
            cur += len(d)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(NVBV_HEAD.pack(magic_out, len(meta_bytes), n))
        f.write(meta_bytes)
        for ic in idx_chunks:
            f.write(ic)
        for fr in frames:
            f.write(fr["data"])
        if audio_bytes:
            f.write(audio_bytes)
    os.replace(tmp, out_path)
    return dict(bytes=os.path.getsize(out_path), frames=n, keyframes=len(keyframes), audio_len=len(audio_bytes))


class NVBVReader:
    """Random-access reader for NVBV0001 and NVBV0002 bundles."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        head = self._f.read(NVBV_HEAD.size)
        if len(head) != NVBV_HEAD.size:
            self.close()
            raise ValueError("NVBV header truncated")
        magic, meta_len, n = NVBV_HEAD.unpack(head)
        if magic not in (NVBV_MAGIC, NVBV_MAGIC_V2):
            self.close()
            raise ValueError(f"bad NVBV magic: {magic!r}")
        self.magic = magic
        self.meta = json.loads(self._f.read(meta_len).decode("utf-8"))
        self.entries = []
        if magic == NVBV_MAGIC_V2:
            raw_entries = []
            for _ in range(n):
                packed = _read_uvarint_stream(self._f, (1 << 35) - 1)
                disp = _read_uvarint_stream(self._f, (1 << 32) - 1)
                raw_entries.append((packed >> 3, disp, packed & 7))
            cur = self._f.tell()
            for i, (ln, disp, flags) in enumerate(raw_entries):
                self.entries.append(dict(
                    i=i, off=cur, len=ln, disp=disp,
                    key=bool(flags & NVBV_FLAG_KEY),
                    show=bool(flags & NVBV_FLAG_SHOW),
                    xref=bool(flags & NVBV_FLAG_XREF),
                ))
                cur += ln
            self.audio_off = cur
        else:
            raw_idx = self._f.read(n * NVBV_IDX.size)
            if len(raw_idx) != n * NVBV_IDX.size:
                self.close()
                raise ValueError("NVBV index truncated")
            for i in range(n):
                off, ln, disp, flags, _, _ = NVBV_IDX.unpack_from(raw_idx, i * NVBV_IDX.size)
                self.entries.append(dict(
                    i=i, off=off, len=ln, disp=disp,
                    key=bool(flags & NVBV_FLAG_KEY),
                    show=bool(flags & NVBV_FLAG_SHOW),
                    xref=bool(flags & NVBV_FLAG_XREF),
                ))
            self.audio_off = (self.entries[-1]["off"] + self.entries[-1]["len"]) if self.entries else (NVBV_HEAD.size + meta_len)
        self.audio_len = int(self.meta.get("audio_len", 0))

    def close(self):
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def frame_bytes(self, idx):
        e = self.entries[idx]
        self._f.seek(e["off"])
        data = self._f.read(e["len"])
        if len(data) != e["len"]:
            raise IOError(f"NVBV truncated at frame {idx}")
        return data

    def keyframe_for_disp(self, target_disp):
        """Return coding index of the latest keyframe at or before target_disp."""
        best = 0
        for e in self.entries:
            if e["key"] and e["disp"] <= target_disp:
                best = e["i"]
        return best

    def audio_bytes(self):
        if self.audio_len <= 0:
            return b""
        self._f.seek(self.audio_off)
        return self._f.read(self.audio_len)


def pack_blk_dir_to_nvbv(chain_dir, out_path, src_video=None, extra_meta=None):
    """Bundle a `bchain.py` output directory (`enc.json` + `fNNN.blk`) into one seekable NVBV file."""
    enc = json.load(open(os.path.join(chain_dir, "enc.json"), "r", encoding="utf-8"))
    frames = []
    for fr in enc["frames"]:
        i = int(fr["i"])
        fp = os.path.join(chain_dir, f"f{i:03d}.blk")
        if not os.path.exists(fp):
            fp = os.path.join(chain_dir, f"f{i:04d}.blk")
        data = open(fp, "rb").read()
        frames.append(dict(
            data=data,
            disp=int(fr.get("disp", i)),
            key=bool(fr.get("key", i == 0)),
            show=not bool(fr.get("hidden", False)),
            xref=bool(fr.get("xref", False)),
        ))

    audio_bytes = b""
    audio_ext = ""
    if src_video and os.path.exists(src_video):
        info = ffprobe_info(src_video)
        has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
        if has_audio:
            with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tf:
                tmp_a = tf.name
            try:
                r = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src_video, "-map", "0:a:0", "-c:a", "copy", *FF_EXACT, tmp_a])
                if r.returncode == 0 and os.path.exists(tmp_a):
                    audio_bytes = open(tmp_a, "rb").read()
                    audio_ext = "m4a"
            finally:
                if os.path.exists(tmp_a):
                    os.unlink(tmp_a)

    meta = dict(
        row=enc.get("row", ""),
        struct=enc.get("struct", ""),
        step=enc.get("step", 0),
        clip=enc.get("clip", ""),
        audio_ext=audio_ext,
    )
    if extra_meta:
        meta.update(extra_meta)
    return write_nvbv(out_path, meta, frames, audio_bytes=audio_bytes)


# ------------------------------------------------------------------ Variant-pair & remux-twin scanner
def sample_luma_thumbs(video_path, step_s=2.0, max_samples=45):
    """Extract 32x18 uint8 luma thumbnails every step_s seconds via ffmpeg (fast, low RAM)."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-threads", "2",
        "-i", video_path,
        "-vf", f"fps=1/{step_s:.3f},scale=32:18:flags=area,format=gray",
        "-frames:v", str(max_samples),
        "-an", "-sn", "-f", "rawvideo", "-",
    ]
    r = _run(cmd, timeout=120)
    if r.returncode != 0 or not r.stdout:
        return np.zeros((0, 18, 32), dtype=np.uint8)
    raw = r.stdout
    n = len(raw) // (32 * 18)
    if n <= 0:
        return np.zeros((0, 18, 32), dtype=np.uint8)
    return np.frombuffer(raw[: n * 32 * 18], dtype=np.uint8).reshape(n, 18, 32).copy()


def pair_similarity(th_a, th_b, rmse_thresh=14.0):
    """Best alignment between two thumbnail sequences (within +-3 samples) -> (match_frac, offset_samples, mean_rmse)."""
    na, nb = len(th_a), len(th_b)
    if na < 2 or nb < 2:
        return 0.0, 0, 999.0
    fa = th_a.astype(np.float32)
    fb = th_b.astype(np.float32)
    best = (0.0, 0, 999.0)
    for off in range(-3, 4):
        sa = max(0, off)
        sb = max(0, -off)
        m = min(na - sa, nb - sb)
        if m < 2:
            continue
        diff = fa[sa : sa + m] - fb[sb : sb + m]
        rmse = np.sqrt((diff * diff).mean(axis=(1, 2)))
        pix_ok = (np.abs(diff) <= 18.0).mean(axis=(1, 2)) >= 0.70
        frac = float(((rmse <= rmse_thresh) | pix_ok).mean())
        mean_r = float(rmse.mean())
        if (frac, -mean_r) > (best[0], -best[2]):
            best = (frac, off, mean_r)
    return best


def scan_video_dedup_candidates(root, rel_paths=None, same_folder_only=True, min_match_frac=0.65, log=None):
    """Scan videos under root to find:
      - exact_file_dups: byte-identical files (already deduped by imgarc SHA-256)
      - remux_twins: identical coded video packet stream in different containers
      - variant_pairs: high visual similarity pairs (provider -> leecher) for cross-file delta coding
    """
    if rel_paths is None:
        rel_paths = []
        for r, _, fs in os.walk(root):
            for fn in sorted(fs):
                if os.path.splitext(fn)[1].lower() in VIDEO_EXTS:
                    rel_paths.append(os.path.relpath(os.path.join(r, fn), root))

    entries = []
    by_fsha = collections.defaultdict(list)
    by_vsha = collections.defaultdict(list)

    for rel in sorted(rel_paths):
        full = os.path.join(root, rel)
        try:
            sz = os.path.getsize(full)
            fsha = sha256_file(full)
        except OSError as ex:
            if log:
                log(f"skip {rel}: {ex}")
            continue
        vsha = video_stream_packet_hash(full)
        top = rel.split(os.sep, 1)[0] if os.sep in rel else "."
        e = dict(path=rel, size=sz, file_sha=fsha, video_sha=vsha, top_folder=top)
        entries.append(e)
        by_fsha[fsha].append(e)
        if vsha:
            by_vsha[vsha].append(e)

    exact_dups = [grp for grp in by_fsha.values() if len(grp) > 1]

    # Remux twins: same coded video packets, different file bytes
    remux_twins = []
    for vsha, grp in by_vsha.items():
        distinct_files = {e["file_sha"]: e for e in grp}
        if len(distinct_files) > 1:
            ordered = sorted(distinct_files.values(), key=lambda x: (-x["size"], x["path"]))
            remux_twins.append(dict(
                video_sha=vsha,
                provider=ordered[0]["path"],
                leechers=[x["path"] for x in ordered[1:]],
                saved_bytes_est=sum(x["size"] for x in ordered[1:]),
            ))

    # Deduplicate to one representative per distinct video stream before thumbnail matching,
    # keeping the union of top-level folders across duplicates/remux twins so a copy in
    # e.g. Personal Favorites never hides a same-folder variant pair in the artist folder!
    folders_by_key = collections.defaultdict(set)
    for e in entries:
        folders_by_key[e["video_sha"] or e["file_sha"]].add(e["top_folder"])
    reps = []
    seen_v = set()
    for e in sorted(entries, key=lambda x: (-x["size"], x["path"])):
        key = e["video_sha"] or e["file_sha"]
        if key in seen_v:
            continue
        seen_v.add(key)
        e = dict(e)
        e["all_folders"] = folders_by_key[key]
        e["thumbs"] = sample_luma_thumbs(os.path.join(root, e["path"]))
        reps.append(e)

    variant_pairs = []
    claimed_leechers = set()
    for i in range(len(reps)):
        a = reps[i]
        if a["path"] in claimed_leechers or len(a["thumbs"]) < 2:
            continue
        for j in range(i + 1, len(reps)):
            b = reps[j]
            if b["path"] in claimed_leechers or len(b["thumbs"]) < 2:
                continue
            if same_folder_only and not (a["all_folders"] & b["all_folders"]):
                continue
            frac, off, mean_r = pair_similarity(a["thumbs"], b["thumbs"])
            if frac >= min_match_frac:
                variant_pairs.append(dict(
                    provider=a["path"],
                    leecher=b["path"],
                    match_frac=round(frac, 3),
                    offset_samples=off,
                    mean_rmse=round(mean_r, 2),
                    provider_size=a["size"],
                    leecher_size=b["size"],
                ))
                claimed_leechers.add(b["path"])

    return dict(
        scanned=len(entries),
        exact_dup_groups=len(exact_dups),
        remux_twins=remux_twins,
        variant_pairs=variant_pairs,
    )


# ------------------------------------------------------------------ Archive Video Store (<plain>/video/)
class _ProviderFrames:
    """Display-indexed provider with a bounded RGB window, shared by encode and playback."""

    def __init__(self, path, blk_root, ext_loader):
        self.path, self.blk_root, self.ext_loader = path, blk_root, ext_loader
        with NVBVReader(path) as reader:
            n = sum(e['show'] for e in reader.entries)
            self.shape = (n, reader.meta['h'], reader.meta['w'], 3)
        self.window = max(1, min(32, (96 << 20) // max(1, int(np.prod(self.shape[1:])))))
        self.start, self.frames = 0, ()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        from nvc.nma import unified_codec as UC
        if not 0 <= index < len(self):
            raise IndexError(index)
        if not self.start <= index < self.start + len(self.frames):
            self.frames = ()
            count = min(self.window, len(self) - index)
            frames, _ = UC.decode_nvbv_frames(self.path, self.blk_root, ext_loader=self.ext_loader,
                                             start_disp=index, max_frames=count)
            if frames.shape != (count, *self.shape[1:]):
                raise ValueError('incomplete provider window')
            self.start, self.frames = index, frames
        return self.frames[index - self.start]


class VideoStore:
    """Manages <plain>/video/ objects and maps alongside imgarc and audio stages.

    Layout inside <plain>/video/:
      obj/<aa>/<sha256>.vstream   provider raw coded video stream (remux-twin dedup)
      obj/<aa>/<sha256>.audio     optional stream-copied audio track for remux twin
      obj/<aa>/<sha256>.nvbv      coded unified blk video bundle
      map/<sha256(path)[:32]>.json  per-archive-name descriptor
    """

    def __init__(self, plain, cache=None):
        self.plain = plain
        self.root = os.path.join(plain, "video")
        self.obj_dir = os.path.join(self.root, "obj")
        self.map_dir = os.path.join(self.root, "map")
        self.cache = os.path.join(cache or tempfile.gettempdir(), "video-built")
        self.maps = {}
        self.load()

    def sig(self):
        try:
            return tuple(sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(self.map_dir)))
        except OSError:
            return ()

    def load(self):
        self.maps = {}
        if not os.path.isdir(self.map_dir):
            return
        for e in os.scandir(self.map_dir):
            if not e.name.endswith(".json"):
                continue
            try:
                m = json.load(open(e.path, "r", encoding="utf-8"))
                self.maps[m["path"]] = m
            except Exception:
                continue

    def _obj_path(self, sha, ext):
        return os.path.join(self.obj_dir, sha[:2], f"{sha}.{ext}")

    def _map_path(self, path):
        return os.path.join(self.map_dir, hashlib.sha256(path.encode("utf-8", errors="surrogateescape")).hexdigest()[:32] + ".json")

    def store_remux_twin(self, rel_path, src_path, video_sha=None):
        """Store a video by separating its coded video stream (deduped by video_sha) + audio copy.

        Returns map dict; verifies rebuilt file's video framemd5 matches the source.
        """
        vsha = video_sha or video_stream_packet_hash(src_path)
        if not vsha:
            raise RuntimeError(f"could not hash video stream of {src_path}")
        src_ext = os.path.splitext(rel_path)[1].lower().lstrip(".") or "mp4"
        v_ext = "mp4" if src_ext in ("mp4", "mov", "m4v") else "mkv"
        v_obj = self._obj_path(vsha, v_ext)
        os.makedirs(os.path.dirname(v_obj), exist_ok=True)
        if not os.path.exists(v_obj):
            tmp_v = v_obj + ".tmp." + v_ext
            r = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src_path, "-map", "0:v:0", "-c:v", "copy", "-copyts", "-an", "-sn", *FF_EXACT, tmp_v])
            if r.returncode != 0:
                if os.path.exists(tmp_v):
                    os.unlink(tmp_v)
                v_ext = "mkv"
                v_obj = self._obj_path(vsha, v_ext)
                tmp_v = v_obj + ".tmp.mkv"
                r = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src_path, "-map", "0:v:0", "-c:v", "copy", "-an", "-sn", *FF_EXACT, tmp_v])
                if r.returncode != 0:
                    if os.path.exists(tmp_v):
                        os.unlink(tmp_v)
                    raise RuntimeError(f"video extract failed: {r.stderr.decode(errors='replace')[:200]}")
            _move_atomic(tmp_v, v_obj)

        asha = audio_stream_packet_hash(src_path)
        a_obj = None
        a_ext = "m4a" if v_ext == "mp4" else "mka"
        if asha:
            a_obj = self._obj_path(asha, a_ext)
            os.makedirs(os.path.dirname(a_obj), exist_ok=True)
            if not os.path.exists(a_obj):
                tmp_a = a_obj + ".tmp." + a_ext
                r = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src_path, "-map", "0:a:0", "-c:a", "copy", "-copyts", "-vn", "-sn", *FF_EXACT, tmp_a])
                if r.returncode == 0 and os.path.exists(tmp_a):
                    _move_atomic(tmp_a, a_obj)
                else:
                    if os.path.exists(tmp_a):
                        os.unlink(tmp_a)
                    asha = None

        st_src = os.stat(src_path)
        ext = src_ext if src_ext in ("mp4", "mkv", "mov") else "mkv"

        # Deterministic rebuild + check
        os.makedirs(self.cache, exist_ok=True)
        built_tmp = os.path.join(self.cache, f"check_{hashlib.sha256(rel_path.encode()).hexdigest()[:16]}.{ext}")
        self._mux_remux(v_obj, a_obj if asha else None, built_tmp)
        try:
            rebuilt_vsha = video_stream_packet_hash(built_tmp)
            if rebuilt_vsha != vsha:
                raise RuntimeError(f"rebuilt video packet hash differs for {rel_path}")
            if asha:
                rebuilt_asha = audio_stream_packet_hash(built_tmp)
                if rebuilt_asha != asha:
                    raise RuntimeError(f"rebuilt audio packet hash differs for {rel_path}")
            out_sz = os.path.getsize(built_tmp)
            out_sha = sha256_file(built_tmp)
        finally:
            if os.path.exists(built_tmp):
                os.unlink(built_tmp)

        m = dict(
            version=1,
            mode="remux_twin",
            path=rel_path,
            video_sha=vsha,
            video_ext=v_ext,
            audio_sha=asha,
            audio_ext=a_ext if asha else None,
            container=ext,
            size=out_sz,
            built_sha=out_sha,
            mtime_ns=st_src.st_mtime_ns,
            mode_bits=st_src.st_mode & 0o777,
            stored_bytes=os.path.getsize(v_obj) + (os.path.getsize(a_obj) if asha and a_obj and os.path.exists(a_obj) else 0),
        )
        os.makedirs(self.map_dir, exist_ok=True)
        mp = self._map_path(rel_path)
        with open(mp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
        os.replace(mp + ".tmp", mp)
        self.maps[rel_path] = m
        return m

    @staticmethod
    def _mux_remux(v_obj, a_obj, out_path):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", v_obj]
        if a_obj:
            cmd += ["-i", a_obj, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy"]
        else:
            cmd += ["-map", "0:v:0", "-c:v", "copy"]
        if out_path.endswith((".mp4", ".mov")):
            cmd += ["-movflags", "+faststart"]
        cmd += [*FF_EXACT, out_path]
        r = _run(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"remux rebuild failed: {r.stderr.decode(errors='replace')[:200]}")

    def store_nvbv(self, rel_path, src_path, cfg, provider_rel=None, max_frames=None, log=None):
        """Encode src_path into an immutable seekable NVBV bundle inside <plain>/video/obj/.

        If provider_rel is already stored as an NVBV in this store, decodes its frames and
        encodes rel_path with cross-file LOAD_FILE delta references against that provider!
        """
        from nvc.nma import unified_codec as UC

        blk_root = cfg.get("blk_root") or UC.default_blk_root()
        provider_info = None
        prov_nvbv_sha = None
        if provider_rel and provider_rel in self.maps and self.maps[provider_rel].get("mode") == "nvbv":
            pm = self.maps[provider_rel]
            prov_nvbv_sha = pm["nvbv_sha"]
            prov_obj = self._obj_path(prov_nvbv_sha, "nvbv")
            if os.path.exists(prov_obj):
                p_frames = _ProviderFrames(prov_obj, blk_root, self._make_ext_loader(blk_root))
                provider_info = dict(provider_sha=bytes.fromhex(prov_nvbv_sha), provider_frames=p_frames, frame_offset=0)

        os.makedirs(self.cache, exist_ok=True)
        tmp_nvbv = os.path.join(self.cache, f"enc_{os.getpid()}_{hashlib.sha256(rel_path.encode()).hexdigest()[:16]}.nvbv")
        before = os.stat(src_path)
        try:
            info = UC.encode_video_nvbv(src_path, tmp_nvbv, cfg, provider_info=provider_info, max_frames=max_frames, log=log)
            after = os.stat(src_path)
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("source changed during video encode")
            # Only callers with a single-writer imgarc fallback opt in. Never
            # publish an expanded bundle (or discard a required provider).
            limit = cfg.get("_original_fallback_max_bytes", 0)
            if (max_frames is None and not provider_rel and rel_path not in self.maps
                    and 0 < after.st_size <= limit and info["bytes"] > after.st_size + 160):
                os.unlink(tmp_nvbv)
                return dict(mode="keep_original", candidate_bytes=info["bytes"],
                            meta=info["meta"], stored_bytes=0)
        except BaseException:
            for path in (tmp_nvbv, tmp_nvbv + ".tmp"):
                if os.path.exists(path):
                    os.unlink(path)
            raise
        nvbv_sha = sha256_file(tmp_nvbv)
        obj_path = self._obj_path(nvbv_sha, "nvbv")
        os.makedirs(os.path.dirname(obj_path), exist_ok=True)
        if not os.path.exists(obj_path):
            _move_atomic(tmp_nvbv, obj_path)
        else:
            if sha256_file(obj_path) != nvbv_sha:
                raise RuntimeError('Existing NVBV object hash mismatch; repair the store before resuming')
            os.unlink(tmp_nvbv)

        # Build playable wrap once to record exact size + SHA-256 for FUSE getattr/read
        built_tmp = os.path.join(self.cache, f"wrap_{os.getpid()}_{nvbv_sha[:16]}.mp4")
        UC.decode_nvbv_to_mp4(obj_path, built_tmp, blk_root, ext_loader=self._make_ext_loader(blk_root))
        out_sz = os.path.getsize(built_tmp)
        out_sha = sha256_file(built_tmp)
        if cfg.get("_no_keep_built_cache"):
            os.unlink(built_tmp)
        else:
            final_cached = os.path.join(self.cache, f"{out_sha}.mp4")
            os.replace(built_tmp, final_cached)

        st_src = os.stat(src_path)
        used_prov = prov_nvbv_sha if info.get("ext_refs_used", 0) > 0 else None
        # Bundle self-contained libblkdec runtime assets once into <plain>/models/ (provider class)
        from nvc.nma import models as M
        ms = M.ModelStore(self.plain)
        pid = int(info.get("meta", {}).get("pnet_id", cfg.get("shared_pnet_id", 17)) or 0)
        need_coef = {17: "pnet/nets/uni_coef_snn1.int.npz", 18: "pnet/nets/uni_coef_snn18.int.npz", 19: "pnet/nets/uni_coef_snn19_tiny.int.npz"}.get(pid)
        if "pnet/registry.json" not in ms.entries or (need_coef and need_coef not in ms.entries):
            ms.bundle_blk_runtime_assets(blk_root, pnet_id=pid, asset_root=cfg.get('blk_asset_root'))
        m = dict(
            version=1,
            mode="nvbv",
            path=rel_path,
            nvbv_sha=nvbv_sha,
            source_size=before.st_size,
            source_key=cfg.get("_source_key"),
            frame_limit=max_frames,
            provider_nvbv_sha=used_prov,
            blk_root=blk_root,
            container="mp4",
            size=out_sz,
            built_sha=out_sha,
            mtime_ns=st_src.st_mtime_ns,
            mode_bits=st_src.st_mode & 0o777,
            stored_bytes=os.path.getsize(obj_path),
            mean_psnr=info.get("mean_psnr"),
            ext_refs_used=info.get("ext_refs_used", 0),
            pnet_used_frames=info.get("pnet_used_frames", 0),
            pnet_saved_bytes=info.get("pnet_saved_bytes", 0),
            meta=info.get("meta", {}),
        )
        os.makedirs(self.map_dir, exist_ok=True)
        mp = self._map_path(rel_path)
        with open(mp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
        os.replace(mp + ".tmp", mp)
        self.maps[rel_path] = m
        return m

    def _make_ext_loader(self, blk_root):
        """Resolve LOAD_FILE (provider .nvbv frames) on demand with per-call memoization."""
        memo = collections.OrderedDict()
        active = set()

        def loader(kind, sha_bytes, frame_idx):
            if kind != 2:  # LOAD_FILE
                return None
            sh = sha_bytes.hex()
            if sh not in memo:
                p = self._obj_path(sh, "nvbv")
                if not os.path.exists(p):
                    return None
                memo[sh] = _ProviderFrames(p, blk_root, loader)
                if len(memo) > 2:
                    memo.popitem(last=False)
            memo.move_to_end(sh)
            fr = memo[sh]
            if frame_idx is None or not (0 <= frame_idx < len(fr)):
                return None
            if sh in active:
                raise ValueError('cyclic NVBV provider')
            active.add(sh)
            try:
                return fr[frame_idx]
            finally:
                active.remove(sh)

        return loader

    def built(self, rel_path):
        m = self.maps[rel_path]
        os.makedirs(self.cache, exist_ok=True)
        out = os.path.join(self.cache, f"{m['built_sha']}.{m['container']}")
        if os.path.exists(out) and os.path.getsize(out) == m["size"]:
            return out
        tmp = out + ".tmp." + m["container"]
        if m["mode"] == "remux_twin":
            v_obj = self._obj_path(m["video_sha"], m.get("video_ext", "mp4"))
            a_obj = self._obj_path(m["audio_sha"], m.get("audio_ext", "m4a")) if m.get("audio_sha") else None
            self._mux_remux(v_obj, a_obj, tmp)
        elif m["mode"] == "nvbv":
            from nvc.nma import unified_codec as UC

            obj = self._obj_path(m["nvbv_sha"], "nvbv")
            cand_root = m.get("blk_root")
            blk_root = cand_root if (cand_root and os.path.isdir(os.path.join(cand_root, "code", "blk"))) else UC.default_blk_root()
            UC.decode_nvbv_to_mp4(obj, tmp, blk_root, ext_loader=self._make_ext_loader(blk_root))
        else:
            raise RuntimeError(f"unsupported video map mode {m['mode']!r}")
        if sha256_file(tmp) != m["built_sha"]:
            os.unlink(tmp)
            raise RuntimeError(f"rebuilt hash mismatch for {rel_path}")
        os.replace(tmp, out)
        return out

    def stat(self, rel_path):
        m = self.maps[rel_path]
        return dict(size=m["size"], mtime_ns=m["mtime_ns"], mode=m.get("mode_bits", 0o644), stored_bytes=m.get("stored_bytes", m["size"]))

    def read(self, rel_path, offset, size):
        p = self.built(rel_path)
        with open(p, "rb") as f:
            f.seek(offset)
            return f.read(size)

    def objects(self):
        """Yield (filepath, sync_class, size_bytes) for Syncthing pull-order stamping."""
        ref_v = collections.Counter()
        ref_a = collections.Counter()
        prov_nvbv = set()
        for m in self.maps.values():
            if m.get("video_sha"):
                ref_v[m["video_sha"]] += 1
            if m.get("audio_sha"):
                ref_a[m["audio_sha"]] += 1
            if m.get("provider_nvbv_sha"):
                prov_nvbv.add(m["provider_nvbv_sha"])
        seen = set()
        for m in self.maps.values():
            vsha = m.get("video_sha")
            if vsha and ("v", vsha) not in seen:
                seen.add(("v", vsha))
                p = self._obj_path(vsha, m.get("video_ext", "mp4"))
                if os.path.exists(p):
                    yield p, ("provider" if ref_v[vsha] > 1 else "standalone"), os.path.getsize(p)
            asha = m.get("audio_sha")
            if asha and ("a", asha) not in seen:
                seen.add(("a", asha))
                p = self._obj_path(asha, m.get("audio_ext", "m4a"))
                if os.path.exists(p):
                    yield p, ("provider" if ref_a[asha] > 1 else "standalone"), os.path.getsize(p)
            nsha = m.get("nvbv_sha")
            if nsha and ("n", nsha) not in seen:
                seen.add(("n", nsha))
                p = self._obj_path(nsha, "nvbv")
                if os.path.exists(p):
                    cl = "provider" if nsha in prov_nvbv else ("leecher" if m.get("provider_nvbv_sha") else "standalone")
                    yield p, cl, os.path.getsize(p)
