"""Shared Model & Per-Folder LoRA Store (<plain>/models/) for nma.

Implements the archive's sync-order tiers for learned assets:
  - provider (2000-01-01 UTC): shared base models (NRef image+video predictor,
    unified probability networks, pattern-set tables) — synced FIRST by Syncthing.
  - cargo    (2000-01-02 UTC): per-folder LoRA adapters — synced SECOND.

Every weight file is immutable and named by its SHA-256 content hash under
<plain>/models/obj/<aa>/<sha256>.npz, with an append-only manifest under
<plain>/models/manifest/<name>.json so two machines never collide on sync.
"""
import collections
import hashlib
import json
import os
import shutil

STAMP = {
    "provider": 946684800,           # 2000-01-01 UTC
    "cargo": 946684800 + 86400,      # 2000-01-02 UTC
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelStore:
    """Content-addressed storage for shared base models (provider) and per-folder LoRAs (cargo)."""

    def __init__(self, plain):
        self.plain = plain
        self.root = os.path.join(plain, "models")
        self.obj_dir = os.path.join(self.root, "obj")
        self.man_dir = os.path.join(self.root, "manifest")
        self.entries = {}
        self.load()

    def load(self):
        self.entries = {}
        if not os.path.isdir(self.man_dir):
            return
        for e in os.scandir(self.man_dir):
            if not e.name.endswith(".json"):
                continue
            try:
                rec = json.load(open(e.path, "r", encoding="utf-8"))
                self.entries[rec["key"]] = rec
            except Exception:
                continue

    def _obj_path(self, sha, ext="npz"):
        return os.path.join(self.obj_dir, sha[:2], f"{sha}.{ext}")

    def put_model(self, key, src_path, role="provider", kind="nref", folder="", note=""):
        """Store an immutable model/table/LoRA file by SHA-256 and write its manifest record."""
        if role not in ("provider", "cargo"):
            raise ValueError(f"role must be 'provider' or 'cargo', got {role!r}")
        if not os.path.exists(src_path):
            raise FileNotFoundError(src_path)
        sha = sha256_file(src_path)
        ext = os.path.splitext(src_path)[1].lstrip(".").lower() or "npz"
        dst = self._obj_path(sha, ext)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            tmp = dst + ".tmp"
            shutil.copyfile(src_path, tmp)
            os.replace(tmp, dst)
        sz = os.path.getsize(dst)
        rec = dict(
            version=1,
            key=key,
            role=role,
            kind=kind,
            folder=folder,
            sha256=sha,
            ext=ext,
            size=sz,
            orig_name=os.path.basename(src_path),
            note=note,
        )
        os.makedirs(self.man_dir, exist_ok=True)
        safe = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        mp = os.path.join(self.man_dir, f"{safe}.json")
        with open(mp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(mp + ".tmp", mp)
        self.entries[key] = rec
        return rec

    def resolve(self, key):
        rec = self.entries.get(key)
        if rec is None:
            return None
        p = self._obj_path(rec["sha256"], rec.get("ext", "npz"))
        if not os.path.exists(p):
            return None
        return p

    def verify_all(self):
        """Verify every bundled model file exists and matches its recorded SHA-256."""
        ok = 0
        bad = []
        for key, rec in sorted(self.entries.items()):
            p = self._obj_path(rec["sha256"], rec.get("ext", "npz"))
            if not os.path.exists(p):
                bad.append((key, "missing"))
            elif sha256_file(p) != rec["sha256"]:
                bad.append((key, "sha256 mismatch"))
            else:
                ok += 1
        return ok, bad

    def objects(self):
        """Yield (filepath, sync_class, size_bytes) for Syncthing pull-order stamping."""
        seen = set()
        for rec in self.entries.values():
            sha = rec["sha256"]
            ext = rec.get("ext", "npz")
            if (sha, ext) in seen:
                continue
            seen.add((sha, ext))
            p = self._obj_path(sha, ext)
            if os.path.exists(p):
                yield p, rec.get("role", "provider"), os.path.getsize(p)

    def summary(self):
        n = collections.Counter()
        b = collections.Counter()
        for _, role, sz in self.objects():
            n[role] += 1
            b[role] += sz
        return dict(provider_files=n["provider"], provider_bytes=b["provider"], cargo_files=n["cargo"], cargo_bytes=b["cargo"])

    def bundle_blk_runtime_assets(self, blk_root, pnet_id=17, *, asset_root=None):
        """Bundle all immutable runtime assets needed by libblkdec (banks, start tables,
        pnet registry, and SNN-PNet Set 15–18 weights) into <plain>/models/ as `provider`
        objects keyed by canonical libblkdec asset names (e.g. 'bank/bank2.npz')."""
        blk_base = asset_root or os.path.dirname(os.path.dirname(blk_root))
        assets = [
            ("bank/bank2.npz", os.path.join(blk_base, "bank", "bank2.npz"), "bank"),
            ("bank/bank13.npz", os.path.join(blk_base, "bank", "bank13.npz"), "bank"),
            ("tables/ALLa.npz", os.path.join(blk_base, "tables", "ALLa.npz"), "table"),
            ("tables/ALLa13s.npz", os.path.join(blk_base, "tables", "ALLa13s.npz"), "table"),
            ("tables/ALLa13v.npz", os.path.join(blk_base, "tables", "ALLa13v.npz"), "table"),
            ("pnet/registry.json", os.path.join(blk_base, "pnet", "registry.json"), "pnet"),
        ]
        for vid in range(81, 93):
            assets.append((f"tables/V{vid}.npz", os.path.join(blk_base, "tables", f"V{vid}.npz"), "table"))
        if int(pnet_id or 0) in (15, 16, 17, 18, 19):
            fnames = ["uni_part_snn1.int.npz", "uni_leaf_snn1.int.npz"]
            if int(pnet_id or 0) in (17, 18):
                fnames.append("uni_coef_snn1.int.npz")
            if int(pnet_id) == 18:
                fnames.append("uni_coef_snn18.int.npz")
            if int(pnet_id) == 19:
                fnames.append("uni_coef_snn19_tiny.int.npz")
            for fn in fnames:
                assets.append((f"pnet/nets/{fn}", os.path.join(blk_base, "pnet", "nets", fn), "pnet"))
        elif int(pnet_id or 0) in (13, 14):
            for fn in ("uni_part_u1.int.npz", "uni_leaf_u1.int.npz"):
                assets.append((f"pnet/nets/{fn}", os.path.join(blk_base, "pnet", "nets", fn), "pnet"))
        nref3_fp = os.path.join(blk_base, "nref3", "nref3_dualmoe32.nref3")
        if os.path.isfile(nref3_fp):
            assets.append(("nref3/nref3_dualmoe32.nref3", nref3_fp, "nref"))
        if int(pnet_id or 0) == 18:
            # Never silently replace an old registry in a mixed archive.
            for key, fp, _ in assets:
                if not os.path.isfile(fp):
                    raise FileNotFoundError(fp)
                if key in self.entries:
                    old = self.resolve(key)
                    if not old or sha256_file(old) != sha256_file(fp):
                        raise ValueError(f"incompatible bundled asset: {key}")
            with open(os.path.join(blk_base, 'pnet', 'registry.json'), encoding='utf-8') as f:
                registry = json.load(f)
            for pid in ('17', '18'):
                entry = registry[pid]
                for part in ('split', 'leaf', 'coef'):
                    net = entry[part]
                    if net['file'] not in fnames or sha256_file(os.path.join(blk_base, 'pnet', 'nets', net['file'])) != net['sha256']:
                        raise ValueError(f"network {pid} {part} hash mismatch")
        added = 0
        for key, fp, kind in assets:
            if key not in self.entries and os.path.exists(fp):
                self.put_model(key, fp, role="provider", kind=kind, note="libblkdec runtime asset")
                added += 1
        return added
