#!/usr/bin/env python3
"""Deterministic parametric rot180 map variant generator from dust_valley_v1 template."""

import copy
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE_MAP = ROOT / "assets" / "maps" / "dust_valley_v1.json"

VARIANTS = [
    ("dust_valley_v1_var1", 15_000, -10_000),
    ("dust_valley_v1_var2", -15_000, 15_000),
]


def shift_rot180_rects(rects, dx, dy):
    """Shifts non-central obstacle pairs while strictly preserving rot180 symmetry."""
    out = []
    for r in rects:
        if "central" in r.get("kind", ""):
            out.append(copy.deepcopy(r))
            continue
        x, y, w, h = r["x_mm"], r["y_mm"], r["w_mm"], r["h_mm"]
        cx = x + w // 2
        # Apply (+dx, +dy) to west half (cx < 500_000), exact (-dx, -dy) to east twin
        sx, sy = (dx, dy) if cx < 500_000 else (-dx, -dy)
        nr = copy.deepcopy(r)
        nr["x_mm"] = x + sx
        nr["y_mm"] = y + sy
        out.append(nr)
    return out


def main():
    base = json.loads(BASE_MAP.read_text(encoding="utf-8"))
    for map_id, dx, dy in VARIANTS:
        m = copy.deepcopy(base)
        m["map_id"] = map_id
        for key in ("obstacles", "cover", "forest", "ridge"):
            if key in m:
                m[key] = shift_rot180_rects(m[key], dx, dy)
        m["content_hash"] = ""
        canonical = json.dumps(m, sort_keys=True, separators=(",", ":")).encode("utf-8")
        m["content_hash"] = hashlib.sha256(canonical).hexdigest()
        out_path = ROOT / "assets" / "maps" / f"{map_id}.json"
        out_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"Generated {out_path.relative_to(ROOT)} (hash={m['content_hash']})")


if __name__ == "__main__":
    main()
