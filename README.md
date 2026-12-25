# TankVex

Pure 10v10 deterministic tank battle simulation (`crates/tank_core`), CTDE MAPPO + PFSP league (`training/`), and Android Spectator Viewer (`TankVex Spectator`).

## Non-Negotiable Core Laws
1. **Pure 10v10 Tank Battle Simulation:** No capture points, score modes, repair pads, respawn, economy, production, shop, inventory, hero skills, or items.
2. **Yolo Only Watches:** Android app is a spectator viewer, never player-controlled.
3. **No Hardcoded Tactics:** Learned policy owns tactics; execution layer owns physical legality and safety only.
4. **Single Source of Simulation Truth:** Rust (`tank_core`) is the sole authority.
5. **Original & License-Free:** Fictional original assets and permissive dependencies only.
6. **Zero-GC Hot Paths:** Zero heap allocation per tick in the Rust hot loop.

## M0 Frozen Specs
See `docs/m0_locked/` and verify integrity with `cd docs/m0_locked && sha256sum -c SHA256SUMS.txt`.

## M1 Quick Verification
```bash
python3 tests/validate_map.py
cargo test --workspace --release
```
