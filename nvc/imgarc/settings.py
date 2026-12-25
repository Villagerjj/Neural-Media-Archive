"""Settings (spec 8): ARCHIVE/imgarc.toml with [defaults] and [[rule]] tables, presets, per-path lookup with the source line."""
import json, re, tomllib
from .fence import Refused
UNLIMITED = 65535
YN = ("cross_folder", "dedup", "keep_xz")
ENUM = dict(search=("fast", "normal", "exhaustive"), png=("pixels", "keep"), jpeg=("jxl", "keep"), other=("skip", "keep"), on_write=("wrap", "whole", "search"))
DEFAULTS = dict(chain=1, cross_folder="yes", search="normal", effort=7, min_gain=10, dedup="yes", png="pixels", jpeg="jxl", keep_xz="yes", other="skip", on_write="wrap", band_mp=8.5, gc_grace_days=30)
ARCHIVE_ONLY = ("gc_grace_days",)
PRESETS = dict(independent=dict(chain=0, cross_folder="no"), balanced=dict(chain=1, cross_folder="yes", search="normal", effort=7, min_gain=10),
               smallest=dict(chain=8, cross_folder="yes", search="exhaustive", effort=9, min_gain=0))
PRESET_NOTE = dict(independent="every picture whole; vault PNG part about 10.1 GB (ESTIMATE)", balanced="default; about 7.1-7.3 GB (ESTIMATE)",
                   smallest="about 6.5 GB at roughly six times the encode time (ESTIMATE, not measured)")
HELP = dict(chain="0 | 1 | N | unlimited: longest run of references under a picture (0 = every picture whole, 1 = references to whole pictures only)",
            cross_folder="yes | no: may a picture be stored as a difference from a picture in another folder", search="fast | normal | exhaustive: how hard to look for a reference",
            effort="1..9: JPEG XL effort", min_gain="0..100: a reference must be at least this many percent smaller than the picture stored whole", dedup="yes | no: identical pictures / files share one stored object",
            png="pixels | keep: samples + metadata, or the original file bytes", jpeg="jxl | keep: reversible JPEG XL recompression, or as it is",
            keep_xz="yes | no: xz wrapper for files stored as bytes when it saves 5 % (files over 8 MiB: only if their first 4 MiB do)",
            other="skip | keep: files that are not PNG / JPEG / WebP / GIF", on_write="wrap | whole | search: what a library write does at once", band_mp="0 | megapixels: pictures over band_mp * 21 / 17 MP are coded in bands (0 = never)",
            gc_grace_days="days >= 0: how long an unneeded file stays before gc may delete it (whole archive)")
PLAIN, REPLAN, NEW = "a plain `repack` applies it to stored pictures", "stored pictures follow only with `repack --replan`", "it holds for files packed or written from now on"


def effect(key, old, new):
    """What has to be run for a change of one setting to reach pictures that are already stored (13.4)."""
    if old == new: return "unchanged"
    if key == "chain": return PLAIN + " (required: chains deeper than the limit)" if new < old else REPLAN + " (a longer chain is allowed, not required)"
    if key == "cross_folder": return PLAIN + " (required: links across folders)" if new == "no" else REPLAN + " (links across folders are allowed, not required)"
    if key in ("min_gain", "search", "band_mp"): return REPLAN
    if key == "effort": return PLAIN + " (lower stored efforts are coded again)" if new > old else "nothing is coded again (a higher stored effort counts as matching)"
    if key == "dedup": return PLAIN + (" (required: shared objects get private copies)" if new == "no" else " (private copies are merged again)")
    if key == "png": return "codable PNGs stored as files become pixels only with `repack --pixels`" if new == "pixels" else "cannot be done for PNGs already stored as pixels (the original stream is not stored); " + NEW
    if key in ("jpeg", "keep_xz"): return PLAIN
    return NEW


def norm(key, v, where=""):
    """Validates one value; returns its stored form or raises Refused naming the place."""
    def bad():
        raise Refused("setting %s: value %r is out of range%s; allowed: %s" % (key, v, where, HELP[key]))
    if key not in DEFAULTS:
        raise Refused("unknown setting %r%s" % (key, where))
    if isinstance(v, str) and key not in ENUM and key not in YN and v != "unlimited":
        try:
            v = float(v) if "." in v else int(v)
        except ValueError:
            bad()
    if key in YN:
        v = {True: "yes", False: "no", "true": "yes", "false": "no"}.get(v, v)
        return v if v in ("yes", "no") else bad()
    if key in ENUM:
        return v if v in ENUM[key] else bad()
    if isinstance(v, bool): bad()
    if key == "chain":
        if v == "unlimited": return UNLIMITED
        return v if isinstance(v, int) and 0 <= v <= UNLIMITED else bad()
    if key == "effort": return v if isinstance(v, int) and 1 <= v <= 9 else bad()
    if key == "min_gain": return v if isinstance(v, (int, float)) and 0 <= v <= 100 else bad()
    return v if isinstance(v, (int, float)) and v >= 0 else bad()


def show(key, v):
    return "unlimited" if key == "chain" and v == UNLIMITED else str(v)


def pat_re(p):
    """'*' any run inside one name, '?' one character, '**' any number of whole folders; the whole path must match."""
    comps = p.split("/"); out = ""
    for i, c in enumerate(comps):
        last = i == len(comps) - 1
        if c == "**":
            out += ".*" if last else "(?:[^/]+/)*"
        else:
            out += "".join("[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch) for ch in c) + ("" if last else "/")
    return re.compile(out, re.S)


def _q(v):
    return json.dumps(v, ensure_ascii=False) if isinstance(v, str) else str(v)


class Settings:
    def __init__(self, text="", name="imgarc.toml"):
        self.d = {k: (v, "built-in default") for k, v in DEFAULTS.items()}; self.rules = []
        try:
            t = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise Refused("%s: %s" % (name, e))
        lines = {}; sec = None; nr = -1                                   # (section, key) -> line number
        for i, l in enumerate(text.split("\n"), 1):
            s = l.strip()
            if s == "[defaults]": sec = "d"
            elif s == "[[rule]]": nr += 1; sec = nr
            else:
                m = re.match(r"([A-Za-z_]+)\s*=", s)
                if m: lines[(sec, m.group(1))] = i
        for k in t:
            if k not in ("defaults", "rule"): raise Refused("%s: unknown table or key %r" % (name, k))
        for k, v in t.get("defaults", {}).items():
            w = " (%s line %d)" % (name, lines.get(("d", k), 0)); self.d[k] = (norm(k, v, w), "[defaults] line %d" % lines.get(("d", k), 0))
        for j, r in enumerate(t.get("rule", [])):
            if not isinstance(r.get("match"), str): raise Refused("%s: rule %d has no match pattern" % (name, j + 1))
            kv = {}
            for k, v in r.items():
                if k == "match": continue
                w = " (%s line %d)" % (name, lines.get((j, k), 0))
                if k in ARCHIVE_ONLY: raise Refused("setting %s holds for the whole archive, not per pattern%s" % (k, w))
                kv[k] = (norm(k, v, w), "rule %r line %d" % (r["match"], lines.get((j, k), 0)))
            self.rules.append((r["match"], pat_re(r["match"]), kv))

    def for_path(self, path, ov=None):
        """-> (values, where each came from). Precedence: built-in < [defaults] < rules top to bottom < one-shot overrides."""
        v = dict(self.d)
        for pat, rx, kv in self.rules:
            if path is not None and rx.fullmatch(path): v.update(kv)
        for k, x in (ov or {}).items():
            v[k] = (x, "this run only")
        return {k: a for k, (a, b) in v.items()}, {k: b for k, (a, b) in v.items()}

    def dump(self):
        out = ["# imgarc settings (specification section 8). Written by the tool; hand comments do not survive `imgarc set`.", "[defaults]"]
        out += ["%s = %s" % (k, _q(show(k, self.d[k][0]) if k == "chain" and self.d[k][0] == UNLIMITED else self.d[k][0])) for k in DEFAULTS]
        for pat, rx, kv in self.rules:
            out += ["", "[[rule]]", "match = %s" % _q(pat)] + ["%s = %s" % (k, _q("unlimited" if k == "chain" and v == UNLIMITED else v)) for k, (v, _) in kv.items()]
        return "\n".join(out) + "\n"

    def set(self, key, value, pattern=None):
        v = norm(key, value)
        if pattern is None:
            self.d[key] = (v, "set"); return
        if key in ARCHIVE_ONLY: raise Refused("setting %s holds for the whole archive, not per pattern" % key)
        for pat, rx, kv in self.rules:
            if pat == pattern:
                kv[key] = (v, "set"); return
        self.rules.append((pattern, pat_re(pattern), {key: (v, "set")}))

    def unset(self, key, pattern=None):
        """Back to the built-in default ([defaults]), or the key out of the rule for this pattern (an emptied rule goes)."""
        if key not in DEFAULTS: raise Refused("unknown setting %r" % key)
        if pattern is None:
            self.d[key] = (DEFAULTS[key], "built-in default"); return
        hit = [r for r in self.rules if r[0] == pattern and key in r[2]]
        if not hit: raise Refused("no rule for %r sets %s" % (pattern, key))
        for r in hit: del r[2][key]
        self.rules = [r for r in self.rules if r[2]]

    def table(self):
        """{(section, key): value}: section '' for [defaults], else 'rule N pattern' (for showing what a set changed)."""
        t = {("", k): v for k, (v, _) in self.d.items()}
        for i, (pat, rx, kv) in enumerate(self.rules):
            t.update({("rule %d %r" % (i + 1, pat), k): v for k, (v, _) in kv.items()})
        return t

    def later(self, key, pattern):
        """Patterns of rules after the one for `pattern` that set the same key (where both match, the later one wins)."""
        i = max((j for j, r in enumerate(self.rules) if r[0] == pattern), default=len(self.rules))
        return [r[0] for r in self.rules[i + 1:] if key in r[2]]

    def preset_of(self, vals):
        """'balanced', or 'balanced + chain=4', for a value table."""
        best = None
        for name, p in PRESETS.items():
            full = dict(DEFAULTS, **p); diff = ["%s=%s" % (k, show(k, vals[k])) for k in DEFAULTS if vals[k] != full[k]]
            if best is None or len(diff) < len(best[1]): best = (name, diff)
        return best[0] + "".join(" + " + d for d in best[1])


def parse_kv(s):
    if "=" not in s: raise Refused("expected key=value, got %r" % s)
    k, v = s.split("=", 1)
    return k.strip(), norm(k.strip(), v.strip(), " (%s)" % s)


def preset(name):
    if name not in PRESETS: raise Refused("unknown preset %r (independent, balanced, smallest)" % name)
    return dict(DEFAULTS, **PRESETS[name])
