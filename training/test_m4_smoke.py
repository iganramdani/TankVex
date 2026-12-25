"""TankVex M4 Smoke & Contract Verification Tests (v2).

Tests:
1. Numerical equivalence: `TankActorNet.forward_sequence` vs step-by-step `TankActorNet.forward`
   across random done resets and alive masks (`max_abs_diff < 1e-5`).
2. Short BC warm-start (`bc_train_on_buffer`) strictly reduces masked 4-head CE loss and handles
   dead tanks + episode done boundaries cleanly; `MAPPOConfig` v2 defaults match locked contract.
3. Mirrored Team 0 / Team 1 slot indexing (`build_team_slots` & `slice_team_obs`).
4. CTDE MAPPO GAE + PPO update (actor-frozen critic warmup vs unfrozen actor update, finite loss).
5. Wilson 95% CI & M4 anti-collapse promotion gate logic.
6. Immutable CheckpointRegistry (rejects overwrite of existing checkpoint ID).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.env_ffi import default_lib_path  # noqa: E402
from training.eval_gauntlet import wilson_ci95  # noqa: E402
from training.mappo import (  # noqa: E402
    MAPPOConfig,
    MAPPOTrainer,
    RolloutBuffer,
    bc_train_on_buffer,
)
from training.models import TankActorNet, TankCentralCriticNet  # noqa: E402
from training.registry import CheckpointRegistry, evaluate_promotion_gate  # noqa: E402
from training.train_m4_kaggle import build_team_slots, slice_team_obs  # noqa: E402


def test_forward_sequence_parity() -> None:
    """Catching test: vectorized [T*B] forward_sequence MUST match step-by-step forward."""
    torch.manual_seed(123)
    t_len, batch_size, hidden_dim = 10, 6, 64
    actor = TankActorNet(hidden_dim=hidden_dim)
    actor.eval()

    self_vec = torch.randn(t_len, batch_size, 24)
    # Alive flag at index 11 (mix of alive and dead tanks)
    self_vec[:, :, 11] = (torch.rand(t_len, batch_size) > 0.2).float()
    # One-hot class at 19:23
    self_vec[:, :, 19:23] = 0.0
    self_vec[:, :, 19] = 1.0

    terrain = torch.randn(t_len, batch_size, 16)
    ally_tokens = torch.randn(t_len, batch_size, 9, 15)
    ally_mask = (torch.rand(t_len, batch_size, 9) > 0.5).float()
    enemy_tokens = torch.randn(t_len, batch_size, 10, 17)
    enemy_mask = (torch.rand(t_len, batch_size, 10) > 0.5).float()
    global_vec = torch.randn(t_len, batch_size, 7)
    h0 = torch.randn(batch_size, hidden_dim)
    dones = (torch.rand(t_len, batch_size) > 0.8).float()

    with torch.no_grad():
        seq_m, seq_s, seq_t, seq_f, seq_h = actor.forward_sequence(
            self_vec, terrain, ally_tokens, ally_mask, enemy_tokens, enemy_mask, global_vec, h0, dones
        )

    h = h0.clone()
    ref_m, ref_s, ref_t, ref_f = [], [], [], []
    for t in range(t_len):
        if t > 0:
            h = h * (1.0 - dones[t - 1]).unsqueeze(-1)
        m, s, tg, f, h = actor(
            self_vec[t],
            terrain[t],
            ally_tokens[t],
            ally_mask[t],
            enemy_tokens[t],
            enemy_mask[t],
            global_vec[t],
            h,
        )
        ref_m.append(m)
        ref_s.append(s)
        ref_t.append(tg)
        ref_f.append(f)

    diffs = [
        (seq_m - torch.stack(ref_m, dim=0)).abs().max().item(),
        (seq_s - torch.stack(ref_s, dim=0)).abs().max().item(),
        (seq_t - torch.stack(ref_t, dim=0)).abs().max().item(),
        (seq_f - torch.stack(ref_f, dim=0)).abs().max().item(),
        (seq_h - h).abs().max().item(),
    ]
    max_diff = max(diffs)
    assert max_diff < 1e-5, f"forward_sequence parity drift: max_diff={max_diff:.2e}"


def test_bc_warmstart_and_config() -> None:
    """Catching test: BC warm-start reduces 4-head masked CE loss & v2 MAPPOConfig locks hold."""
    torch.manual_seed(99)
    np.random.seed(99)
    default_cfg = MAPPOConfig()
    assert default_cfg.gamma == 0.997
    assert default_cfg.rollout_steps == 256
    assert default_cfg.actor_lr == 1e-4
    assert default_cfg.entropy_start == 0.01
    assert default_cfg.entropy_end == 0.003
    assert default_cfg.critic_warmup_updates == 15
    assert default_cfg.mirror_teams is True
    assert 0.25 <= default_cfg.draw_penalty <= 0.35

    cfg = MAPPOConfig(bc_steps=16, bc_epochs=8, bc_lr=3e-3, bc_seed=7001, draw_penalty=0.30)
    d_cfg = cfg.to_dict()
    for key in ("bc_steps", "bc_epochs", "bc_lr", "bc_seed", "draw_penalty", "mirror_teams"):
        assert key in d_cfg, f"Missing config key: {key}"
    assert d_cfg["draw_penalty"] == 0.30 and d_cfg["bc_seed"] == 7001

    t_len, e_n, n_a = 16, 4, 2
    s_vec = np.zeros((t_len, e_n, n_a, 24), dtype=np.float32)
    s_vec[:, :, :, 11] = 1.0
    s_vec[-2:, 0, 1, 11] = 0.0  # dead tank edge case
    s_vec[:, :, :, 19] = 1.0
    obs_buf = {
        "self_vec": s_vec,
        "terrain": np.zeros((t_len, e_n, n_a, 16), dtype=np.float32),
        "ally_tokens": np.zeros((t_len, e_n, n_a, 9, 15), dtype=np.float32),
        "ally_mask": np.ones((t_len, e_n, n_a, 9), dtype=np.float32),
        "enemy_tokens": np.zeros((t_len, e_n, n_a, 10, 17), dtype=np.float32),
        "enemy_mask": np.zeros((t_len, e_n, n_a, 10), dtype=np.float32),
        "global_vec": np.zeros((t_len, e_n, n_a, 7), dtype=np.float32),
        "action_masks": np.ones((t_len, e_n, n_a, 26), dtype=np.float32),
    }
    actions_buf = np.zeros((t_len, e_n, n_a, 4), dtype=np.int64)
    actions_buf[:, :, :, 0] = 2  # consistent move target
    actions_buf[:, :, :, 3] = 1  # consistent fire target
    dones_buf = np.zeros((t_len, e_n), dtype=np.float32)
    dones_buf[7, :] = 1.0

    actor = TankActorNet(hidden_dim=64)
    stats = bc_train_on_buffer(
        actor=actor,
        obs_buf=obs_buf,
        actions_buf=actions_buf,
        dones_buf=dones_buf,
        device=torch.device("cpu"),
        epochs=8,
        lr=5e-3,
        num_minibatches=2,
        chunk_len=8,
    )
    assert np.isfinite(stats["bc_loss_init"]) and np.isfinite(stats["bc_loss_final"])
    assert stats["bc_loss_final"] < stats["bc_loss_init"] * 0.6, f"BC did not converge: {stats}"
    assert stats["bc_acc_fire"] > 0.8, f"BC fire accuracy too low: {stats}"


def test_mirrored_team_slots() -> None:
    """Catching test: mirrored Team 0/1 slot slicing selects [0,2] on even envs and [1,3] on odd."""
    env_teams, my_slots, my_rep = build_team_slots(num_envs=4, n_per_team=2, mirror_teams=True)
    assert env_teams.tolist() == [0, 1, 0, 1]
    assert my_slots.tolist() == [[0, 2], [1, 3], [0, 2], [1, 3]]
    assert my_rep.tolist() == [0, 1, 0, 1]

    fake_obs = {
        "self_vec": np.arange(4 * 20 * 24, dtype=np.float32).reshape(4, 20, 24),
        "terrain": np.zeros((4, 20, 16), dtype=np.float32),
        "ally_tokens": np.zeros((4, 20, 9, 15), dtype=np.float32),
        "ally_mask": np.ones((4, 20, 9), dtype=np.uint8),
        "enemy_tokens": np.zeros((4, 20, 10, 17), dtype=np.float32),
        "enemy_mask": np.zeros((4, 20, 10), dtype=np.uint8),
        "global_vec": np.zeros((4, 20, 7), dtype=np.float32),
        "action_masks": np.ones((4, 20, 26), dtype=np.uint8),
    }
    s_v, _, _, a_m, _, _, _, am = slice_team_obs(fake_obs, my_slots)
    assert s_v.shape == (4, 2, 24)
    assert a_m.dtype == np.float32 and am.dtype == np.float32
    assert np.array_equal(s_v[0, 0], fake_obs["self_vec"][0, 0])
    assert np.array_equal(s_v[0, 1], fake_obs["self_vec"][0, 2])
    assert np.array_equal(s_v[1, 0], fake_obs["self_vec"][1, 1])
    assert np.array_equal(s_v[1, 1], fake_obs["self_vec"][1, 3])


def test_mappo_warmup_and_update() -> None:
    torch.manual_seed(7)
    np.random.seed(7)
    cfg = MAPPOConfig(
        num_envs=4,
        rollout_steps=8,
        n_per_team=2,
        ppo_epochs=2,
        num_minibatches=2,
        critic_warmup_updates=1,
        hidden_dim=64,
    )
    device = torch.device("cpu")
    actor = TankActorNet(hidden_dim=cfg.hidden_dim)
    critic = TankCentralCriticNet(hidden_dim=cfg.hidden_dim)
    trainer = MAPPOTrainer(actor, critic, cfg, device)

    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.n_per_team, cfg.hidden_dim)
    for _ in range(cfg.rollout_steps):
        s_vec = np.zeros((4, 2, 24), dtype=np.float32)
        s_vec[:, :, 11] = 1.0  # alive
        s_vec[:, :, 19] = 1.0  # Light
        am = np.ones((4, 2, 26), dtype=np.float32)
        buf.add(
            self_vec=s_vec,
            terrain=np.zeros((4, 2, 16), dtype=np.float32),
            ally_tokens=np.zeros((4, 2, 9, 15), dtype=np.float32),
            ally_mask=np.ones((4, 2, 9), dtype=np.float32),
            enemy_tokens=np.zeros((4, 2, 10, 17), dtype=np.float32),
            enemy_mask=np.zeros((4, 2, 10), dtype=np.float32),
            global_vec=np.zeros((4, 2, 7), dtype=np.float32),
            action_masks=am,
            h_in=np.zeros((4, 2, cfg.hidden_dim), dtype=np.float32),
            critic_tokens=np.random.randn(4, 20, 20).astype(np.float32),
            critic_mask=np.ones((4, 20), dtype=np.float32),
            critic_global=np.zeros((4, 7), dtype=np.float32),
            actions=np.zeros((4, 2, 4), dtype=np.int64),
            logp=np.full((4, 2), -2.0, dtype=np.float32),
            r_win=np.zeros((4,), dtype=np.float32),
            r_hp=np.full((4,), 0.05, dtype=np.float32),
            r_ff=np.zeros((4,), dtype=np.float32),
            values=np.zeros((4,), dtype=np.float32),
            dones=np.zeros((4,), dtype=np.float32),
        )
    buf.compute_gae(np.zeros((4,), dtype=np.float32), cfg.gamma, cfg.gae_lambda)

    # Update 1: Critic warmup -> actor weights MUST remain identical!
    w_before = actor.head_move.weight.detach().clone()
    st1 = trainer.update(buf, progress_frac=0.0)
    assert st1["actor_frozen"] == 1.0
    assert torch.equal(w_before, actor.head_move.weight.detach()), "Actor mutated during warmup!"
    assert np.isfinite(st1["value_loss"])

    # Update 2: Actor unfrozen -> weights MUST update and losses must be finite!
    st2 = trainer.update(buf, progress_frac=0.5)
    assert st2["actor_frozen"] == 0.0
    assert not torch.equal(w_before, actor.head_move.weight.detach()), "Actor did not update!"
    assert np.isfinite(st2["policy_loss"]) and np.isfinite(st2["entropy"])


def test_registry_and_promotion_gate() -> None:
    lo, hi = wilson_ci95(15.0, 20)
    assert 0.50 < lo < 0.75 < hi < 0.95

    # Anti-collapse floor failure: aggregate 60% but Defensive is 30% (< 40%)
    fail_metrics = {
        "aggregate_win_rate": 0.60,
        "per_personality": {
            "Brawler": {"win_rate": 0.75},
            "Flanker": {"win_rate": 0.70},
            "Defensive": {"win_rate": 0.30},
            "SniperOverwatch": {"win_rate": 0.65},
        },
    }
    g_fail = evaluate_promotion_gate(fail_metrics)
    assert not g_fail["promoted"] and not g_fail["pass_anti_collapse"]

    pass_metrics = {
        "aggregate_win_rate": 0.62,
        "per_personality": {
            "Brawler": {"win_rate": 0.70},
            "Flanker": {"win_rate": 0.65},
            "Defensive": {"win_rate": 0.50},
            "SniperOverwatch": {"win_rate": 0.63},
        },
    }
    g_pass = evaluate_promotion_gate(pass_metrics, prev_champion_wr=0.55)
    assert g_pass["promoted"]

    with tempfile.TemporaryDirectory() as tmp:
        reg = CheckpointRegistry(Path(tmp))
        m_path = reg.register(
            ckpt_id="m4_test_0001",
            trainer_state={"dummy": 1},
            sim_commit="95e8e2f4",
            abi_version=1,
            obs_schema_version=11,
            config={"lr": 1e-4},
            seed_suite_version="m4_2v2_het_v1",
            opponent_pool=["Brawler", "Flanker", "Defensive", "SniperOverwatch"],
            gauntlet_metrics=pass_metrics,
            behavior_audit={"stuck_step_rate": 0.01},
            replay_samples=[{"seed": 1001, "state_hash": "0x0"}],
            promotion_gate=g_pass,
        )
        assert m_path.exists()
        assert reg.latest_champion_weights() is not None
        try:
            reg.register(
                ckpt_id="m4_test_0001",
                trainer_state={"dummy": 2},
                sim_commit="95e8e2f4",
                abi_version=1,
                obs_schema_version=11,
                config={"lr": 1e-4},
                seed_suite_version="m4_2v2_het_v1",
                opponent_pool=["Brawler"],
                gauntlet_metrics=pass_metrics,
                behavior_audit={},
                replay_samples=[],
                promotion_gate=g_pass,
            )
            raise AssertionError("Registry allowed overwriting existing checkpoint!")
        except FileExistsError:
            pass


def main() -> None:
    test_forward_sequence_parity()
    test_bc_warmstart_and_config()
    test_mirrored_team_slots()
    test_mappo_warmup_and_update()
    test_registry_and_promotion_gate()
    has_lib = default_lib_path(REPO_ROOT).exists()
    print(f"M4_SMOKE_PASS seq_parity=ok bc_warmstart=ok mirror_slots=ok ffi_cdylib_present={has_lib}")


if __name__ == "__main__":
    main()
