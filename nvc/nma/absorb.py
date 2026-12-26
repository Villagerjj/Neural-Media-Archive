#!/usr/bin/env python3
"""Absorb writable overlay/ changes directly into an NMA archive — NO master folder required!

Folds files added/edited on Android (DroidFS), SteamOS (Steam Deck), or Linux under:
  <plain>/overlay/files/<relpath>
  <plain>/overlay/tombstones/<sha256(relpath)>.del

into the compressed base stores:
  - Deleted paths (tombstones): removes matching audio/map/*.json, video/map/*.json,
    and imgarc journal names (via Archive.delete), then removes the tombstone.
  - Added/edited FLACs: encodes into lossless NAA00003 (.nms3, frame_size=65536) via
    AudioNmsStore with bit-exact PCM verification, then removes the overlay copy.
  - Added/edited playlists, JPEGs, PNGs, MP3s, other files: packs into imgarc via
    Archive.write/pack, verifies byte-exact readback, then removes the overlay copy.
  - Optional --gc: cleans up unreferenced audio/obj, audio/art, and imgarc objects.

Usage:
  python3 -m nvc.nma.absorb <plain_archive_dir> [--cache <cache_dir>] [--dry-run] [--gc]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from nvc.imgarc.archive import Archive
from nvc.nma import hifi_audio as HA


def _clean_empty_dirs(root: str):
    if not os.path.isdir(root):
        return
    for dp, ds, fs in os.walk(root, topdown=False):
        if dp == root:
            continue
        if not os.listdir(dp):
            try:
                os.rmdir(dp)
            except OSError:
                pass


def absorb_overlay(plain: str, cache: str = None, dry_run: bool = False, gc: bool = False, frame_size: int = 65536):
    plain = os.path.realpath(plain)
    ov_files = os.path.join(plain, "overlay", "files")
    ov_tombs = os.path.join(plain, "overlay", "tombstones")
    cache = cache or os.path.join(plain, "cache")
    os.makedirs(cache, exist_ok=True)

    # 1. Discover tombstones and overlay files
    tombstones = []  # list of (tomb_file, rel)
    if os.path.isdir(ov_tombs):
        for fn in sorted(os.listdir(ov_tombs)):
            if not fn.endswith(".del"):
                continue
            tp = os.path.join(ov_tombs, fn)
            try:
                rec = json.load(open(tp, "r", encoding="utf-8"))
                rel = (rec.get("path") or "").strip("/")
                if rel:
                    tombstones.append((tp, rel))
            except Exception as ex:
                print(f"  [warn] unreadable tombstone {fn}: {ex}", flush=True)

    new_files = []  # list of (full_path, rel)
    if os.path.isdir(ov_files):
        for dp, _, fs in os.walk(ov_files):
            for fn in sorted(fs):
                if fn.endswith(".cowtmp"):
                    continue
                fp = os.path.join(dp, fn)
                if os.path.islink(fp):
                    continue
                rel = os.path.relpath(fp, ov_files).replace(os.sep, "/")
                new_files.append((fp, rel))

    print(f"Overlay scan in {plain}: {len(new_files)} added/edited file(s), {len(tombstones)} deletion tombstone(s)", flush=True)
    if dry_run or (not new_files and not tombstones and not gc):
        for _, rel in tombstones:
            print(f"  [DEL ] {rel}")
        for fp, rel in new_files:
            print(f"  [ADD ] {rel} ({os.path.getsize(fp):,} B)")
        return dict(absorbed_files=0, absorbed_deletes=0, dry_run=dry_run)

    nms = HA.AudioNmsStore(plain, cache)
    nms.load()

    # 2. Apply deletions (tombstones)
    del_count = 0
    arc = Archive(plain, write=True, cache=cache)
    try:
        for tp, rel in tombstones:
            # Remove from AudioNmsStore if present
            if rel in nms.maps:
                mp = nms.map_path(rel)
                if os.path.exists(mp):
                    os.unlink(mp)
                nms.maps.pop(rel, None)
                print(f"  [DEL audio] {rel}", flush=True)
            # Remove from video/map if present
            vmap = os.path.join(plain, "video", "map", hashlib.sha256(rel.encode("utf-8")).hexdigest()[:32] + ".json")
            if os.path.exists(vmap):
                os.unlink(vmap)
                print(f"  [DEL video] {rel}", flush=True)
            # Remove from imgarc if present
            if arc.exists(rel):
                arc.delete(rel)
                print(f"  [DEL imgarc] {rel}", flush=True)
            # Remove tombstone
            if os.path.exists(tp):
                os.unlink(tp)
            del_count += 1
    finally:
        arc.close()

    # 3. Absorb new/edited files (FLAC -> NMS3; everything else -> imgarc)
    flacs = [(fp, rel) for fp, rel in new_files if rel.lower().endswith(".flac")]
    others = [(fp, rel) for fp, rel in new_files if not rel.lower().endswith(".flac")]
    absorbed = 0

    if flacs:
        nms.load()
        for fp, rel in flacs:
            orig_sz = os.path.getsize(fp)
            st = os.stat(fp)
            with open(fp, "rb") as f:
                orig_bytes = f.read()
            pcm, raw_pcm, hdr = HA.decode_flac_file_pcm(fp)
            si = hdr["streaminfo"]
            sr, ch, bits = si["sr"], si["ch"], si["bits"]
            pcm_sha = HA.sha256_bytes(raw_pcm)
            pcm_md5 = HA.md5_bytes(raw_pcm)
            meta_blocks, meta_total_bytes, _ = nms._build_meta_blocks_json(hdr["preserved"])

            pcm_key = (pcm_sha, sr, ch, bits, len(pcm))
            if pcm_key in nms.pcm_index:
                o_sha, o_ext, flen = nms.pcm_index[pcm_key]
                if not flen:
                    f1 = HA.encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=1, strip=True)
                    flen = HA.parse_flac_bytes(f1)["frames_len"]
                m = dict(
                    version=3 if o_ext == "nms3" else 2, format="nms", path=rel,
                    size=nms._compute_rebuilt_size(meta_total_bytes, flen),
                    mtime_ns=st.st_mtime_ns, mode_bits=st.st_mode & 0o777, stored_bytes=0,
                    pcm_sha256=pcm_sha, pcm_md5=pcm_md5,
                    sr=sr, ch=ch, bits=bits, total_samples=len(pcm),
                    audio_mode="pcm_ref", obj_sha=o_sha, obj_ext=o_ext, frames_len=flen,
                    meta_blocks=meta_blocks,
                )
                if o_sha in nms.obj_refs:
                    m["ref_obj_sha"], m["ref_obj_ext"] = nms.obj_refs[o_sha]
                nms._write_map(m)
                nms._verify_rebuilt(rel, pcm_sha, hdr["preserved"], expected_si=si)
                print(f"  [NMS dup  ] {rel} ({orig_sz/1e6:.2f} MB -> 0.00 MB exact PCM match)", flush=True)
            else:
                orig_stripped = HA.strip_flac_bytes(orig_bytes)
                flac8_stripped = HA.encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=8, strip=True)
                best_bytes = flac8_stripped if len(flac8_stripped) < len(orig_stripped) else orig_stripped
                best_mode, best_ext = "flac_frames", "flac"
                cand = HA.encode_nms3_binary(pcm, sr, bits, frame_size=frame_size)
                if len(cand) < len(best_bytes):
                    dec_p, _ = HA.decode_nms3_binary(cand)
                    if HA.sha256_bytes(HA.pcm_to_packed_bytes(dec_p, bits)) != pcm_sha:
                        raise RuntimeError(f"NMS3 verification failed on {rel}")
                    best_bytes, best_mode, best_ext = cand, "nms3", "nms3"
                obj_sha = HA.sha256_bytes(best_bytes)
                dst_obj = nms.obj_path(obj_sha, best_ext)
                os.makedirs(os.path.dirname(dst_obj), exist_ok=True)
                if not os.path.exists(dst_obj):
                    tmp = dst_obj + f".{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        f.write(best_bytes)
                    os.replace(tmp, dst_obj)
                if best_ext == "flac":
                    flen = HA.parse_flac_bytes(best_bytes)["frames_len"]
                else:
                    f1 = HA.encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=1, strip=True)
                    flen = HA.parse_flac_bytes(f1)["frames_len"]
                m = dict(
                    version=3 if best_ext == "nms3" else 2,
                    format="nms", path=rel,
                    size=nms._compute_rebuilt_size(meta_total_bytes, flen),
                    mtime_ns=st.st_mtime_ns, mode_bits=st.st_mode & 0o777, stored_bytes=len(best_bytes),
                    pcm_sha256=pcm_sha, pcm_md5=pcm_md5,
                    sr=sr, ch=ch, bits=bits, total_samples=len(pcm),
                    audio_mode=best_mode, obj_sha=obj_sha, obj_ext=best_ext, frames_len=flen,
                    meta_blocks=meta_blocks,
                )
                nms._write_map(m)
                nms._verify_rebuilt(rel, pcm_sha, hdr["preserved"], expected_si=si)
                print(f"  [NMS {best_mode:4s}] {rel} ({orig_sz/1e6:.2f} -> {len(best_bytes)/1e6:.2f} MB, {100*len(best_bytes)/max(orig_sz,1):.1f}%)", flush=True)
            # Remove any stale imgarc entry with the same path and remove overlay file
            arc_rm = Archive(plain, write=True, cache=cache)
            try:
                if arc_rm.exists(rel):
                    arc_rm.delete(rel)
            finally:
                arc_rm.close()
            os.unlink(fp)
            absorbed += 1

    if others:
        arc = Archive(plain, write=True, cache=cache)
        try:
            for fp, rel in others:
                st = os.stat(fp)
                with open(fp, "rb") as f:
                    data = f.read()
                arc.write(rel, data, mtime_ns=st.st_mtime_ns, mode=st.st_mode & 0o777)
                # Verify exact readback before removing overlay file!
                rb = arc.read(rel, 0, None)
                if rb != data:
                    raise RuntimeError(f"imgarc readback mismatch on {rel}")
                os.unlink(fp)
                absorbed += 1
                print(f"  [IMGARC  ] {rel} ({len(data):,} B verified)", flush=True)
        finally:
            arc.close()

    _clean_empty_dirs(ov_files)

    # 4. Optional garbage collection of unreferenced audio objects (scans BOTH NMS & legacy maps; fail-closed!)
    gc_freed = 0
    if gc:
        from nvc.nma import audio as legacy_audio
        legacy_store = legacy_audio.Store(plain, cache=cache)
        live_obj = set()
        live_art = set()
        map_dir = os.path.join(plain, "audio", "map")
        if os.path.isdir(map_dir):
            for fn in sorted(os.listdir(map_dir)):
                if not fn.endswith(".json"):
                    continue
                mp = os.path.join(map_dir, fn)
                try:
                    with open(mp, "r", encoding="utf-8") as fh:
                        m = json.load(fh)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"absorb gc refused: unreadable audio map {fn}: {exc}") from exc
                if m.get("format") == "nms":
                    am = m.get("audio_mode")
                    oext = m.get("obj_ext") or (
                        "nms3" if am in ("nms3", "nms3_ref") else ("nms" if am == "nms_loop" else "flac")
                    )
                    if m.get("obj_sha"):
                        live_obj.add(f"{m['obj_sha']}.{oext}")
                    if m.get("ref_obj_sha"):
                        live_obj.add(f"{m['ref_obj_sha']}.{m.get('ref_obj_ext') or 'flac'}")
                    for blk in m.get("meta_blocks", []):
                        if "art_sha" in blk:
                            ext = "pic.xz" if blk.get("art_xz") else "pic"
                            live_art.add(f"{blk['art_sha']}.{ext}")
                else:
                    live_obj.update(legacy_store.m_objects(m))
        for sub, live in (("obj", live_obj), ("art", live_art)):
            d = os.path.join(plain, "audio", sub)
            if not os.path.isdir(d):
                continue
            for dp, _, fs in os.walk(d):
                for fn in fs:
                    if fn not in live:
                        p = os.path.join(dp, fn)
                        gc_freed += os.path.getsize(p)
                        os.unlink(p)
        print(f"  [GC] Reclaimed {gc_freed/1e6:.2f} MB of unreferenced audio objects", flush=True)

    return dict(absorbed_files=absorbed, absorbed_deletes=del_count, gc_freed_bytes=gc_freed)


def main():
    ap = argparse.ArgumentParser(description="Absorb NMA overlay/ additions, edits, and deletions into compressed archive stores.")
    ap.add_argument("plain", help="Decrypted (plain) NMA archive directory")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gc", action="store_true", help="Reclaim unreferenced audio objects after applying deletions")
    args = ap.parse_args()
    res = absorb_overlay(args.plain, cache=args.cache, dry_run=args.dry_run, gc=args.gc)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
