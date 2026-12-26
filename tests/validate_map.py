#!/usr/bin/env python3
"""Deterministic Map v1 JSON Validator (M1 Gate)."""
import collections
import hashlib
import json
import sys

MAP_PATH = "assets/maps/dust_valley_v1.json"

def validate_map(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["width_mm"] == 1_000_000 and data["height_mm"] == 1_000_000
    assert data["cell_size_mm"] == 5_000
    assert data["grid_w"] == 200 and data["grid_h"] == 200
    assert data["symmetry"] == "rot180"

    # 1. Verify canonical content hash
    recorded_hash = data["content_hash"]
    check_obj = dict(data)
    check_obj["content_hash"] = ""
    computed = hashlib.sha256(
        json.dumps(check_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_hash == computed, f"content_hash mismatch: {recorded_hash} != {computed}"

    # 2. Verify rot180 symmetry on all rect lists
    W, H = data["width_mm"], data["height_mm"]
    for key in ["obstacles", "cover", "forest", "ridge"]:
        rects = {(r["x_mm"], r["y_mm"], r["w_mm"], r["h_mm"], r["kind"]) for r in data[key]}
        for (x, y, w, h, k) in rects:
            rx, ry = W - (x + w), H - (y + h)
            assert (rx, ry, w, h, k) in rects, f"rot180 violation in {key}: {(x, y, w, h, k)}"

    # 3. Verify rot180 symmetry on spawns
    spawns = data["spawns"]
    t0 = [s for s in spawns if s["team"] == 0]
    t1 = [s for s in spawns if s["team"] == 1]
    assert len(t0) == len(t1) and len(t0) >= 10, f"Expected >=10 spawns/team, got {len(t0)} vs {len(t1)}"
    t1_set = {(s["x_mm"], s["y_mm"], s["heading_brads"]) for s in t1}
    for s in t0:
        rx, ry = W - s["x_mm"], H - s["y_mm"]
        rh = (s["heading_brads"] + 32768) % 65536
        assert (rx, ry, rh) in t1_set, f"spawn rot180 mismatch: {s}"

    # 4. Build 200x200 nav/LOS blocker grid
    grid = [[0] * 200 for _ in range(200)]
    for obs in data["obstacles"]:
        gx0 = max(0, obs["x_mm"] // 5000)
        gy0 = max(0, obs["y_mm"] // 5000)
        gx1 = min(200, (obs["x_mm"] + obs["w_mm"] + 4999) // 5000)
        gy1 = min(200, (obs["y_mm"] + obs["h_mm"] + 4999) // 5000)
        for gy in range(gy0, gy1):
            for gx in range(gx0, gx1):
                grid[gy][gx] = 1

    # 5. Spawn LOS check (must be blocked between opposing spawns)
    def ray_blocked(x0, y0, x1, y1):
        steps = 400
        for i in range(steps + 1):
            x = x0 + (x1 - x0) * i // steps
            y = y0 + (y1 - y0) * i // steps
            gx, gy = min(199, max(0, x // 5000)), min(199, max(0, y // 5000))
            if grid[gy][gx] == 1:
                return True
        return False

    for a in t0:
        for b in t1:
            assert ray_blocked(a["x_mm"], a["y_mm"], b["x_mm"], b["y_mm"]), (
                f"Spawn LOS NOT blocked between {a} and {b}"
            )

    # 6. Nav connectivity & >= 10m (2x2 cell) corridor width via 2x2 clearance BFS
    def passable_2x2(gx, gy):
        return (
            0 <= gx < 199 and 0 <= gy < 199
            and grid[gy][gx] == 0 and grid[gy][gx + 1] == 0
            and grid[gy + 1][gx] == 0 and grid[gy + 1][gx + 1] == 0
        )

    start = (t0[0]["x_mm"] // 5000, t0[0]["y_mm"] // 5000)
    goal = (t1[0]["x_mm"] // 5000, t1[0]["y_mm"] // 5000)
    assert passable_2x2(*start) and passable_2x2(*goal)
    seen = {start}
    q = collections.deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if (nx, ny) not in seen and passable_2x2(nx, ny):
                seen.add((nx, ny))
                q.append((nx, ny))
    assert goal in seen, "Spawns not connected with >= 10m corridor"

    # 7. Quadrant cover density & flank route existence
    quads = [0, 0, 0, 0]
    for c in data["cover"] + data["forest"] + data["ridge"]:
        cx = c["x_mm"] + c["w_mm"] // 2
        cy = c["y_mm"] + c["h_mm"] // 2
        qi = (0 if cx < 500_000 else 1) + (0 if cy < 500_000 else 2)
        quads[qi] += 1
    assert all(q > 0 for q in quads), f"Empty cover quadrant: {quads}"

    # Verify outer flank gullies around ridges are passable (2x2)
    assert (20, 80) in seen and (178, 118) in seen, "Flank gullies not reachable"

    print(f"MAP VALIDATION PASS: {data['map_id']} (rot180, spawn LOS blocked, 10m corridor BFS ok, quads={quads})")

if __name__ == "__main__":
    validate_map(sys.argv[1] if len(sys.argv) > 1 else MAP_PATH)
