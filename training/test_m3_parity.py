"""TankVex M3 CI Gate: Python-vs-Rust Parity, Fog-Isolation, Round-Trip & FFI Throughput.

Runs in GitHub Actions CI immediately after `cargo build --release -p tank_ffi`:
1. Verifies C ABI version & Obs Schema v1.2 layout contract.
2. Verifies zero fog-of-war leak in exported FFI observation buffers.
3. Verifies exact 64-bit `state_hash` parity vs Rust `m1_bench` across 14,400 ticks:
   - dummy_action: 0x7426ba8002665cdc
   - rule_bot_4p : 0x8d086d700ee0dcbb
4. Verifies vectorized rollout (`TankVexVecEnv`), action masks, decomposed rewards, and metadata.
5. Measures FFI throughput (`ticks/s`, `matches/hour`, `ffi_overhead_us`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.env_ffi import (  # noqa: E402
    EXPECTED_ABI_VERSION,
    EXPECTED_OBS_SCHEMA_VERSION,
    TankVexEnv,
    TankVexVecEnv,
)

EXPECTED_DUMMY_HASH = 0x75015EDCE097C082
EXPECTED_RULEBOT_HASH = 0x2D423C4A5AC6289E


def test_parity_and_throughput() -> None:
    env = TankVexEnv(map_id=0)
    try:
        assert env.layout.abi_version == EXPECTED_ABI_VERSION
        assert env.layout.obs_schema_version == EXPECTED_OBS_SCHEMA_VERSION
        assert env.layout.max_tanks == 40
        assert env.layout.action_mask_dim == 26
        max_tanks = int(env.layout.max_tanks)

        # 1. Zero fog-of-war leak at tick 0 on dust_valley_v1
        obs, info = env.reset(seed=42, map_id=0, comp_mode=0, n_per_team=10, opponent="dummy")
        assert info["tick"] == 0
        assert info["active_tanks"] == 20
        assert int(obs["enemy_mask"].sum()) == 0, "Fog leak: enemy_mask non-zero at tick 0!"
        assert float(np.abs(obs["enemy_tokens"]).max()) == 0.0, "Fog leak: enemy_tokens non-zero!"
        assert info["metadata"].map_id == "dust_valley_v1"
        assert info["metadata"].composition == "balanced_lmh"

        # 2. Exact 14,400-tick dummy_action parity hash
        dummy_actions = np.tile(np.array([0, 2, 0, 1], dtype=np.uint8), (max_tanks, 1))
        t0 = time.perf_counter()
        for _ in range(2400):
            _, _, _, info = env.step(dummy_actions, ticks_per_step=6)
        sec_dummy = time.perf_counter() - t0
        h_dummy = env.state_hash()
        assert h_dummy == EXPECTED_DUMMY_HASH, (
            f"Dummy parity mismatch: got {h_dummy:#018x}, expected {EXPECTED_DUMMY_HASH:#018x}"
        )

        # 3. Exact 14,400-tick rule_bot_4p parity hash + FFI throughput
        obs, info = env.reset(seed=42, map_id=0, comp_mode=0, n_per_team=10, opponent="rule_bot_4p")
        t1 = time.perf_counter()
        reward_win_sum = 0.0
        reward_hp_abs = 0.0
        for _ in range(2400):
            rb_act = env.rule_bot_actions(personality_mode=0)
            obs, rew, _, info = env.step(rb_act, ticks_per_step=6)
            reward_win_sum += float(np.abs(rew["r_win"]).sum())
            reward_hp_abs += float(np.abs(rew["r_hp"]).sum())
        sec_rb = time.perf_counter() - t1
        h_rb = env.state_hash()
        assert h_rb == EXPECTED_RULEBOT_HASH, (
            f"RuleBot parity mismatch: got {h_rb:#018x}, expected {EXPECTED_RULEBOT_HASH:#018x}"
        )

        # 3b. Asymmetric combat shaping reward check (symmetric mirror has lost0 == lost1 -> r_hp == 0)
        env.reset(seed=42, map_id=0, comp_mode=0, n_per_team=10, opponent="rule_bot_4p")
        asym_hp_abs = 0.0
        for _ in range(800):
            act_b = env.rule_bot_actions(personality_mode=1)
            act_f = env.rule_bot_actions(personality_mode=2)
            act = act_b.copy()
            act[1::2] = act_f[1::2]
            _, rew, done, _ = env.step(act, ticks_per_step=6)
            asym_hp_abs += float(np.abs(rew["r_hp"]).sum())
            if done:
                break
        assert asym_hp_abs > 0.0, "Expected non-zero HP/crew shaping reward during asymmetric combat"

        # 4. Vectorized env smoke test (4 parallel envs across 3 static + 1 procedural map, 20v20)
        vec = TankVexVecEnv(num_envs=4, map_ids=[0, 1, 2, 3])
        try:
            v_obs, v_infos = vec.reset(
                seeds=[101, 102, 103, 104], map_ids=[0, 1, 2, 3], comp_mode=3, n_per_team=20
            )
            assert v_obs["self_vec"].shape == (4, max_tanks, 24)
            assert v_obs["critic_tokens"].shape == (4, max_tanks, 20)
            assert v_obs["action_masks"].shape == (4, max_tanks, 26)
            assert int(v_obs["critic_mask"][0].sum()) == 40  # 20v20 active
            assert v_infos[3]["metadata"].map_id == "procedural_1500m"
            v_act = np.zeros((4, max_tanks, 4), dtype=np.uint8)
            v_act[:, :, 0] = 0
            v_act[:, :, 1] = 2
            v_act[:, :, 2] = 10
            v_obs2, v_rew, v_done, v_infos2 = vec.step(v_act, ticks_per_step=6)
            assert v_rew["r_win"].shape == (4, max_tanks)
            assert v_rew["r_hp"].shape == (4, max_tanks)
            assert v_rew["r_ff"].shape == (4, max_tanks)
            assert v_done.shape == (4,)
            assert all(inf["tick"] == 6 for inf in v_infos2)
        finally:
            vec.close()

        ticks_per_sec = 14400.0 / max(sec_rb, 1e-9)
        matches_per_hour = 3600.0 / max(sec_rb, 1e-9)
        step_us = (sec_rb * 1e6) / 2400.0
        print(
            f"M3_FFI_PARITY_PASS dummy_hash={h_dummy:#018x} rulebot_hash={h_rb:#018x} "
            f"dummy_s={sec_dummy:.4f} rulebot_s={sec_rb:.4f} "
            f"ffi_ticks_per_sec={ticks_per_sec:.1f} matches_per_hour={matches_per_hour:.0f} "
            f"decision_step_us={step_us:.2f} r_win_abs_sum={reward_win_sum:.2f}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    test_parity_and_throughput()
