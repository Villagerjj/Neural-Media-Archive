"""High-throughput parallel whole-Vault video encoder for nma.

Saturates all CPU cores with zero per-frame fork/WPP overhead by running
N independent video workers (BLKC_THREADS=1, BLK_WAVEPAR=0 per worker), while:
  1. Deduplicating exact byte-identical copies and remux twins with zero encode work.
  2. Scheduling variant-pair providers before leechers so leechers use LOAD_FILE
     cross-file delta coding against their decoded provider NVBV.
  3. Applying per-pyramid-level evolved fast-search priors (key / L0 / L1 / L2 / L3+)
     plus shared probability networks (Set 14 / Set 16 C SNN-PNet).
  4. Resuming cleanly after any interruption (already-stored videos skipped by mtime/size).
"""
import concurrent.futures
import json
import os
import sys
import time

from nvc.nma import config as nma_cfg
from nvc.nma import video as V

# Built-in per-level fast-search prior presets (refined further by scripts/evolve_fast_prior.py)
FAST_PRIORS = {
    "fast1": {
        "key": "fast1,bl_w2=4,bl_rnd=2,bl_it=2",
        "L0":  "fast1,bl_w2=4,bl_rnd=2,bl_it=2",
        "L1":  "fast1,bl_w2=4,bl_rnd=2,bl_it=2",
        "L2":  "fast1,bl_w2=4,bl_rnd=2,bl_it=2",
        "L3":  "fast1,bl_w2=4,bl_rnd=2,bl_it=2",
    },
    "vault_turbo": {
        "key": "fast2,i_p1_bits=64,i_small_nk=1,i_early=0.6,ptgate=8,palu=8",
        "L0":  "fast2,bl_w2=4,bl_rnd=2,bl_it=2,leaf_nk=4,rect_full=1,p1_bits=64,ptgate=8",
        "L1":  "fast2,bl_w2=4,bl_rnd=1,bl_it=2,leaf_nk=4,norect=1,nosmall=1,ptgate=12",
        "L2":  "fast2,bl_w2=4,bl_rnd=1,bl_it=1,leaf_nk=3,norect=1,nosmall=1,blgate=0.6,ptgate=16",
        "L3":  "fast2,noblend=1,norect=1,nosmall=1,leaf_nk=2,mvx2=0,mvxw=4,early=256,early_rms=0.8,ptgate=24",
    },
    "vault_ultra": {
        "key": "fast2,i_nosmall=1,i_early=0.8,ptgate=16,palu=4",
        "L0":  "fast2,bl_w2=4,bl_rnd=1,bl_it=1,leaf_nk=3,norect=1,nosmall=1,ptgate=16",
        "L1":  "fast2,noblend=1,norect=1,nosmall=1,leaf_nk=2,mvx2=0,mvxw=4,early=192,early_rms=0.7,ptgate=24",
        "L2":  "fast2,noblend=1,norect=1,nosmall=1,leaf_nk=2,mvx2=0,mvxw=4,early=256,early_rms=0.8,ptgate=32",
        "L3":  "fast2,noblend=1,norect=1,nosmall=1,leaf_nk=1,mvx2=0,mvxw=2,early=512,early_rms=1.0,td32=1.0,td16=1.0,ptgate=32",
    },
}


_WORK_DIR = os.environ.get("NVC_WORK") or os.path.expanduser("~/nvc-work")
EVO_DIR = os.environ.get("NMA_EVO_DIR") or os.path.join(_WORK_DIR, "research", "blk", "fast_evo")
EVO2_DIR = os.environ.get("NMA_EVO2_DIR") or os.path.join(_WORK_DIR, "research", "blk", "fast_evo_v2")

# Canonical Pareto champion map (clean names -> winning non-dominated held-out JSONs)
PRIOR_ALIASES = {
    "evolved_allrounder": os.path.join(EVO2_DIR, "evolved_quality_v2.json"),
    "evolved_turbo":      os.path.join(EVO2_DIR, "evolved_quality_v2.json"),   # v2 Pareto champ beats v1 turbo on BOTH speed & size!
    "evolved_balanced":   os.path.join(EVO2_DIR, "evolved_balanced_v2.json"),
    "evolved_ultra":      os.path.join(EVO_DIR,  "evolved_ultra.json"),        # v1 ultra remains held-out speed king
    "evolved_quality_v2": os.path.join(EVO2_DIR, "evolved_quality_v2.json"),
    "evolved_turbo_v2":   os.path.join(EVO2_DIR, "evolved_turbo_v2.json"),
}


def load_prior(name_or_path):
    """Load a per-level fast-search prior dict by preset name, evolved champion name, or JSON file path."""
    if not name_or_path or name_or_path in ("exhaustive", "off", "none"):
        return None
    if name_or_path == "evolved_turbo_fast":
        # Same as evolved_turbo (evolved_quality_v2) with L0 norect=1 so L0 stays on C11 wavefront
        # instead of falling back to Python sb_body (-7..13% encode time at +0.08% bytes!)
        base = load_prior("evolved_turbo")
        if base and "L0" in base:
            base = dict(base)
            base["L0"] = base["L0"].replace("norect=0", "norect=1")
        return base
    alias = PRIOR_ALIASES.get(name_or_path)
    if alias and os.path.isfile(alias):
        d = json.load(open(alias, "r", encoding="utf-8"))
        return d.get("prior", d)
    for ddir in (EVO2_DIR, EVO_DIR):
        evo_cand = os.path.join(ddir, f"{name_or_path}.json")
        if os.path.isfile(evo_cand):
            d = json.load(open(evo_cand, "r", encoding="utf-8"))
            return d.get("prior", d)
    if name_or_path in FAST_PRIORS:
        return dict(FAST_PRIORS[name_or_path])
    if os.path.isfile(name_or_path):
        d = json.load(open(name_or_path, "r", encoding="utf-8"))
        return d.get("prior", d)
    return {"key": name_or_path, "L0": name_or_path, "L1": name_or_path, "L2": name_or_path, "L3": name_or_path}


def apply_prior_env(prior):
    """Apply a per-level fast-search prior dict to the current worker's environment."""
    for k in ("BLK_FAST", "BLK_FAST_KEY", "BLK_FAST_L0", "BLK_FAST_L1", "BLK_FAST_L2", "BLK_FAST_L3"):
        os.environ.pop(k, None)
    if not prior:
        return
    if prior.get("key"):
        os.environ["BLK_FAST_KEY"] = str(prior["key"])
    for lev in ("L0", "L1", "L2", "L3"):
        if prior.get(lev):
            os.environ[f"BLK_FAST_{lev}"] = str(prior[lev])
    if prior.get("L0"):
        os.environ["BLK_FAST"] = str(prior["L0"])


def _encode_one_worker(task):
    """Worker entrypoint (runs in isolated process with BLKC_THREADS=1, BLK_WAVEPAR=0)."""
    rel, full, plain, cache, cfg, provider_rel, prior, max_frames = task
    os.environ["BLKC_THREADS"] = "1"
    os.environ["BLK_WAVEPAR"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    gpu_req = cfg.get("_gpu_mode") or ("exact" if cfg.get("_require_gpu_exact") else "")
    if gpu_req in ("exact", "fast"):
        for key in ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL', 'HSA_OVERRIDE_GFX_VERSION'):
            os.environ.pop(key, None)
        os.environ['HIP_VISIBLE_DEVICES'] = '0'
        os.environ['BLK_GPU'] = gpu_req
        from nvc.nma import unified_codec
        unified_codec._load_blk_modules(cfg['blk_root'])
        import blkc
        expected_mode = 1 if gpu_req == "exact" else 2
        if blkc.gpu_mode() != expected_mode:
            raise RuntimeError(f'HIP mode {gpu_req!r} requested (expected {expected_mode}) but got {blkc.gpu_mode()}')
        blkc.gpu_stats_reset()
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NREF_DEVICE"] = "cpu"
    apply_prior_env(prior)

    t0 = time.perf_counter()
    vs = V.VideoStore(plain, cache)
    cfg_w = dict(cfg, video_threads=1)
    # Prevent unified_codec from overriding our per-level env prior with a single BLK_FAST
    if prior:
        cfg_w["video_speed"] = ""
    m = vs.store_nvbv(rel, full, cfg_w, provider_rel=provider_rel, max_frames=max_frames)
    gpu_calls = sum(s['calls'] for s in blkc.gpu_stats().values()) if gpu_req in ("exact", "fast") else 0
    dt = time.perf_counter() - t0
    return dict(
        path=rel,
        mode=m["mode"],
        gpu_calls=gpu_calls,
        candidate_bytes=m.get("candidate_bytes"),
        stored_bytes=m["stored_bytes"],
        mean_psnr=m.get("mean_psnr"),
        ext_refs_used=m.get("ext_refs_used", 0),
        pnet_saved_bytes=m.get("pnet_saved_bytes", 0),
        sec=round(dt, 2),
        frames=int(m.get("meta", {}).get("frame_count", 0) or 0),
    )


def _link_duplicate(vs, rel, full, src_rel, source_key=None):
    st = os.stat(full)
    src_m = dict(vs.maps[src_rel], path=rel, mtime_ns=st.st_mtime_ns, mode_bits=st.st_mode & 0o777,
                 source_size=st.st_size, source_key=source_key)
    os.makedirs(vs.map_dir, exist_ok=True)
    mp = vs._map_path(rel)
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(src_m, f, indent=1)
    os.replace(mp + ".tmp", mp)
    vs.maps[rel] = src_m
    return src_m


def _complete(vs, rel, st, key, max_frames=None):
    m = vs.maps.get(rel, {})
    if (m.get("mode") != "nvbv" or m.get("frame_limit") != max_frames
            or m.get("mtime_ns") != st.st_mtime_ns
            or m.get("source_size", st.st_size) != st.st_size
            or m.get("source_key") not in (None, key)):
        return False
    sha = m.get("nvbv_sha")
    if not sha:
        return False
    try:
        if os.path.getsize(vs._obj_path(sha, "nvbv")) != m.get("stored_bytes"):
            return False
        provider = m.get("provider_nvbv_sha")
        return not provider or os.path.isfile(vs._obj_path(provider, "nvbv"))
    except OSError:
        return False


def encode_folder_parallel(
    src_dir,
    plain,
    cache,
    cfg=None,
    workers=None,
    prior_name="evolved_turbo",
    max_frames=None,
    only_paths=None,
    log=print,
):
    """Parallel whole-folder video encoder with dedup + variant-pair delta scheduling."""
    cfg = dict(nma_cfg.DEFAULT, **(cfg or {}))
    prior = load_prior(prior_name)
    n_workers = max(1, int(workers or min(12, max(1, (os.cpu_count() or 4) - 2))))

    vs = V.VideoStore(plain, cache)
    if only_paths is not None:
        rel_list = sorted(only_paths)
    else:
        rel_list = []
        for r, _, fs in os.walk(src_dir):
            for fn in sorted(fs):
                if os.path.splitext(fn)[1].lower() in V.VIDEO_EXTS:
                    rel_list.append(os.path.relpath(os.path.join(r, fn), src_dir))

    t0 = time.perf_counter()
    scan = V.scan_video_dedup_candidates(src_dir, rel_paths=rel_list, same_folder_only=True, log=log)
    # A bundle includes the soundtrack. Video-only matches are not aliases.
    by_vsha = {}
    vsha_of = {}
    dups_to_link = []
    skipped = 0
    remaining = []
    for rel in rel_list:
        full = os.path.join(src_dir, rel)
        try:
            st = os.stat(full)
            vsha = V.bundle_key(full)
        except OSError as ex:
            if log:
                log(f"skip unreadable {rel}: {ex}")
            continue
        vsha_of[rel] = vsha
        if _complete(vs, rel, st, vsha, max_frames):
            by_vsha.setdefault(vsha, rel)
            skipped += 1
            continue
        remaining.append((rel, full, vsha))
    # A missing alias may sort before its already stored provider.
    for rel, full, vsha in remaining:
        if vsha in by_vsha:
            dups_to_link.append((rel, full, by_vsha[vsha]))
        else:
            by_vsha[vsha] = rel

    # Map variant pairs at the video-stream level (so duplicate aliases never bypass delta coding)
    # Prefer the stream with more copies/aliases as provider when sizes are similar
    alias_cnt = {v: 1 for v in by_vsha}
    for _, _, canon in dups_to_link:
        v = vsha_of.get(canon)
        if v in alias_cnt:
            alias_cnt[v] += 1

    vp_by_vsha = {}
    if cfg.get("video_cross_file_refs", True):
        for vp in scan.get("variant_pairs", []):
            pv = vsha_of.get(vp["provider"])
            lv = vsha_of.get(vp["leecher"])
            if not pv or not lv or pv == lv:
                continue
            # If the leecher stream has more copies (e.g. canonical anim with dup + twin), flip direction
            if alias_cnt.get(lv, 1) > alias_cnt.get(pv, 1) and pv not in vp_by_vsha:
                pv, lv = lv, pv
            if lv not in vp_by_vsha and pv not in vp_by_vsha:
                vp_by_vsha[lv] = pv

    providers_todo = []
    leechers_todo = []
    for vsha, rel in by_vsha.items():
        full = os.path.join(src_dir, rel)
        st = os.stat(full)
        if _complete(vs, rel, st, vsha, max_frames):
            continue
        if vsha in vp_by_vsha:
            prov_rel = by_vsha[vp_by_vsha[vsha]]
            leechers_todo.append((rel, full, prov_rel))
        else:
            providers_todo.append((rel, full, None))

    if log:
        log(
            f"vault_encode plan: {len(rel_list)} videos | {len(providers_todo)} providers, "
            f"{len(leechers_todo)} variant-pair leechers, {len(dups_to_link)} dup/remux links, "
            f"{skipped} already done | workers={n_workers} prior={prior_name}"
        )

    results = []

    def run_batch(batch, phase_name):
        if not batch:
            return
        tasks = [
            (rel, full, plain, cache, dict(cfg, _source_key=vsha_of[rel]), prov, prior, max_frames)
            for rel, full, prov in batch
        ]
        if n_workers == 1 or len(tasks) == 1:
            for t in tasks:
                r = _encode_one_worker(t)
                results.append(r)
                if log:
                    log(f"  [{phase_name}] {r['path']}: {r['stored_bytes']/1e3:.1f} KB, {r['mean_psnr']:.2f} dB, {r['sec']:.1f}s (xref={r['ext_refs_used']})")
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), max_tasks_per_child=16) as ex:
                futs = {ex.submit(_encode_one_worker, t): t[0] for t in tasks}
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    if log:
                        log(f"  [{phase_name}] {r['path']}: {r['stored_bytes']/1e3:.1f} KB, {r['mean_psnr']:.2f} dB, {r['sec']:.1f}s (xref={r['ext_refs_used']})")

    # Phase 1: encode all providers/standalones in parallel
    run_batch(providers_todo, "provider")
    vs.load()

    # Variant providers always use a canonical path, so link aliases after
    # both phases (including duplicates of a cross-file delta).
    run_batch(leechers_todo, "leecher")
    vs.load()
    linked = 0
    for rel, full, canon in dups_to_link:
        if canon in vs.maps:
            _link_duplicate(vs, rel, full, canon, vsha_of[rel])
            linked += 1

    wall = time.perf_counter() - t0
    tot_bytes = sum(r["stored_bytes"] for r in results)
    tot_frames = sum(r["frames"] for r in results)
    return dict(
        encoded=len(results),
        linked=linked,
        skipped=skipped,
        wall_sec=round(wall, 2),
        total_frames=tot_frames,
        fps=round(tot_frames / max(wall, 1e-6), 3),
        total_stored_bytes=tot_bytes,
        results=results,
    )
