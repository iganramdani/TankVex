"""TankVex M4 Smoke & Contract Verification Tests (v3).

Tests:
1. Numerical equivalence: `TankActorNet.forward_sequence` vs step-by-step `TankActorNet.forward`
   across random done resets and alive masks (`max_abs_diff < 1e-5`).
2. Short BC warm-start (`bc_train_on_buffer`) strictly reduces masked 4-head CE loss and handles
   dead tanks + episode done boundaries cleanly; `MAPPOConfig` v3 defaults match locked contract.
3. Mirrored Team 0 / Team 1 slot indexing (`build_team_slots` & `slice_team_obs`).
4. CTDE MAPPO GAE + PPO update + Layer 0 telemetry (`explained_variance`, `approx_kl`,
   `vf_clip_frac`, `actor_grad_norm`, `critic_grad_norm`).
5. Baker VPT KL-to-frozen-BC anchor freezing, linear decay schedule, and non-zero KL penalty.
6. Critic stability mode (`critic_ortho_init` small output head + `value_clip_eps=0.0` unclipped VF).
7. Exact mathematical equivalence: `grad_accum_full_batch=True` (`num_minibatches=4`) matches
   `num_minibatches=1` full-batch update (`max_abs_diff < 1e-5`).
8. 5-gate Full-Burn Scorecard (including `stuck_step_rate <= 0.05`) & `format_trajectory_row`.
9. Wilson 95% CI, M4 anti-collapse promotion gate, & immutable CheckpointRegistry.
"""

from __future__ import annotations

import argparse
import copy
import json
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
from training.train_m4_kaggle import (  # noqa: E402
    build_team_slots,
    check_midrun_pruner_gate,
    check_post_bc_gate,
    check_u00000_gate,
    collect_bc_demos,
    evaluate_full_burn_scorecard,
    format_trajectory_row,
    parse_bc_personalities,
    reset_mappo_rollout_envs,
    slice_team_obs,
    write_run_manifest,
)


def _make_synthetic_buffer(cfg: MAPPOConfig, seed: int = 7) -> RolloutBuffer:
    rng = np.random.default_rng(seed)
    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.n_per_team, cfg.hidden_dim)
    for t in range(cfg.rollout_steps):
        s_vec = rng.normal(0.0, 0.2, size=(cfg.num_envs, cfg.n_per_team, 24)).astype(np.float32)
        s_vec[:, :, 11] = 1.0  # alive
        if t == cfg.rollout_steps - 1:
            s_vec[0, 1, 11] = 0.0  # dead tank edge case
        s_vec[:, :, 19:23] = 0.0
        s_vec[:, :, 19] = 1.0  # Light
        am = np.ones((cfg.num_envs, cfg.n_per_team, 26), dtype=np.float32)
        buf.add(
            self_vec=s_vec,
            terrain=rng.normal(0.0, 0.1, size=(cfg.num_envs, cfg.n_per_team, 16)).astype(np.float32),
            ally_tokens=np.zeros((cfg.num_envs, cfg.n_per_team, 9, 15), dtype=np.float32),
            ally_mask=np.ones((cfg.num_envs, cfg.n_per_team, 9), dtype=np.float32),
            enemy_tokens=np.zeros((cfg.num_envs, cfg.n_per_team, 10, 17), dtype=np.float32),
            enemy_mask=np.zeros((cfg.num_envs, cfg.n_per_team, 10), dtype=np.float32),
            global_vec=np.zeros((cfg.num_envs, cfg.n_per_team, 7), dtype=np.float32),
            action_masks=am,
            h_in=np.zeros((cfg.num_envs, cfg.n_per_team, cfg.hidden_dim), dtype=np.float32),
            critic_tokens=rng.normal(0.0, 0.5, size=(cfg.num_envs, 20, 20)).astype(np.float32),
            critic_mask=np.ones((cfg.num_envs, 20), dtype=np.float32),
            critic_global=np.zeros((cfg.num_envs, 7), dtype=np.float32),
            actions=np.zeros((cfg.num_envs, cfg.n_per_team, 4), dtype=np.int64),
            logp=np.full((cfg.num_envs, cfg.n_per_team), -2.0, dtype=np.float32),
            r_win=np.zeros((cfg.num_envs,), dtype=np.float32),
            r_hp=rng.normal(0.05, 0.02, size=(cfg.num_envs,)).astype(np.float32),
            r_ff=np.zeros((cfg.num_envs,), dtype=np.float32),
            values=rng.normal(0.1, 0.05, size=(cfg.num_envs,)).astype(np.float32),
            dones=np.zeros((cfg.num_envs,), dtype=np.float32),
        )
    buf.compute_gae(np.zeros((cfg.num_envs,), dtype=np.float32), cfg.gamma, cfg.gae_lambda)
    return buf


def test_forward_sequence_parity() -> None:
    """Catching test: vectorized [T*B] forward_sequence MUST match step-by-step forward."""
    torch.manual_seed(123)
    t_len, batch_size, hidden_dim = 10, 6, 64
    actor = TankActorNet(hidden_dim=hidden_dim)
    actor.eval()

    self_vec = torch.randn(t_len, batch_size, 24)
    self_vec[:, :, 11] = (torch.rand(t_len, batch_size) > 0.2).float()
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
    """Catching test: BC warm-start reduces 4-head masked CE loss & v3 MAPPOConfig defaults hold."""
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
    assert default_cfg.kl_bc_start == 0.0 and default_cfg.kl_bc_end == 0.0
    assert default_cfg.critic_ortho_init is False
    assert default_cfg.grad_accum_full_batch is False

    t_len, e_n, n_a = 16, 4, 2
    s_vec = np.zeros((t_len, e_n, n_a, 24), dtype=np.float32)
    s_vec[:, :, :, 11] = 1.0
    s_vec[-2:, 0, 1, 11] = 0.0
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
    actions_buf[:, :, :, 0] = 2
    actions_buf[:, :, :, 3] = 1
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
    assert np.array_equal(s_v[1, 1], fake_obs["self_vec"][1, 3])


def test_mappo_warmup_and_layer0_telemetry() -> None:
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
    buf = _make_synthetic_buffer(cfg, seed=7)

    w_before = actor.head_move.weight.detach().clone()
    st1 = trainer.update(buf, progress_frac=0.0)
    assert st1["actor_frozen"] == 1.0
    assert torch.equal(w_before, actor.head_move.weight.detach()), "Actor mutated during warmup!"
    assert np.isfinite(st1["explained_variance"]) and st1["critic_grad_norm"] > 0.0
    assert st1["actor_grad_norm"] == 0.0

    st2 = trainer.update(buf, progress_frac=0.5)
    assert st2["actor_frozen"] == 0.0
    assert not torch.equal(w_before, actor.head_move.weight.detach()), "Actor did not update!"
    for k in ("explained_variance", "approx_kl", "vf_clip_frac", "actor_grad_norm", "critic_grad_norm"):
        assert np.isfinite(st2[k]), f"Non-finite Layer 0 telemetry {k}: {st2[k]}"
    assert st2["approx_kl"] >= 0.0
    assert 0.0 <= st2["vf_clip_frac"] <= 1.0
    assert st2["actor_grad_norm"] > 0.0 and st2["critic_grad_norm"] > 0.0


def test_v3_kl_bc_anchor_and_decay() -> None:
    """Catching test: Baker VPT KL-to-BC anchor stays frozen, decays linearly, & penalizes drift."""
    torch.manual_seed(21)
    cfg = MAPPOConfig(
        num_envs=4,
        rollout_steps=6,
        n_per_team=2,
        ppo_epochs=2,
        num_minibatches=2,
        critic_warmup_updates=1,
        kl_bc_start=0.05,
        kl_bc_end=0.0,
        kl_bc_decay_end_update=5,
        hidden_dim=64,
    )
    device = torch.device("cpu")
    actor = TankActorNet(hidden_dim=cfg.hidden_dim)
    critic = TankCentralCriticNet(hidden_dim=cfg.hidden_dim)
    trainer = MAPPOTrainer(actor, critic, cfg, device)
    trainer.snapshot_bc_actor()
    assert trainer.bc_actor is not None
    assert all(not p.requires_grad for p in trainer.bc_actor.parameters())

    buf = _make_synthetic_buffer(cfg, seed=21)
    bc_w0 = trainer.bc_actor.head_move.weight.detach().clone()

    st1 = trainer.update(buf)  # warmup (update 1) -> coef = 0.0
    assert st1["kl_bc_coef"] == 0.0
    st2 = trainer.update(buf)  # first unfrozen (update 2) -> coef = 0.05
    assert abs(st2["kl_bc_coef"] - 0.05) < 1e-6
    assert st2["kl_bc"] >= 0.0
    st3 = trainer.update(buf)  # update 3 -> linear decay between 0.05 and 0.0
    assert 0.0 < st3["kl_bc_coef"] < 0.05
    assert st3["kl_bc"] > 0.0, "KL-to-BC should be strictly positive after actor steps away from BC"
    trainer.update_step = 10
    assert trainer.current_kl_bc_coef() == 0.0
    assert torch.equal(bc_w0, trainer.bc_actor.head_move.weight.detach()), "Frozen BC anchor mutated!"


def test_v3_critic_ortho_init_and_unclipped_vf() -> None:
    """Catching test: Critic ortho init produces small final head & value_clip_eps=0 disables VF clip."""
    torch.manual_seed(33)
    cfg = MAPPOConfig(
        num_envs=4,
        rollout_steps=6,
        n_per_team=2,
        ppo_epochs=2,
        num_minibatches=2,
        value_clip_eps=0.0,
        critic_ortho_init=True,
        critic_warmup_updates=1,
        hidden_dim=64,
    )
    actor = TankActorNet(hidden_dim=cfg.hidden_dim)
    critic = TankCentralCriticNet(hidden_dim=cfg.hidden_dim)
    trainer = MAPPOTrainer(actor, critic, cfg, torch.device("cpu"))

    out_head = critic.value_head[-1]
    assert out_head.weight.detach().abs().max().item() < 0.05
    assert out_head.bias.detach().abs().max().item() == 0.0

    buf = _make_synthetic_buffer(cfg, seed=33)
    st = trainer.update(buf)
    assert st["vf_clip_frac"] == 0.0 and np.isfinite(st["value_loss"])


def test_v3_grad_accum_equivalence() -> None:
    """Catching test: grad_accum_full_batch (mb=4) MUST match exact minibatch=1 full-batch update."""
    torch.manual_seed(55)
    actor_base = TankActorNet(hidden_dim=64)
    critic_base = TankCentralCriticNet(hidden_dim=64)

    cfg_full = MAPPOConfig(
        num_envs=4,
        rollout_steps=6,
        n_per_team=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_updates=0,
        grad_accum_full_batch=False,
        hidden_dim=64,
    )
    cfg_acc = MAPPOConfig(
        num_envs=4,
        rollout_steps=6,
        n_per_team=2,
        ppo_epochs=1,
        num_minibatches=4,
        critic_warmup_updates=0,
        grad_accum_full_batch=True,
        hidden_dim=64,
    )
    buf = _make_synthetic_buffer(cfg_full, seed=55)

    t_full = MAPPOTrainer(copy.deepcopy(actor_base), copy.deepcopy(critic_base), cfg_full, torch.device("cpu"))
    t_acc = MAPPOTrainer(copy.deepcopy(actor_base), copy.deepcopy(critic_base), cfg_acc, torch.device("cpu"))

    np.random.seed(101)
    t_full.update(buf, progress_frac=0.2)
    np.random.seed(101)
    t_acc.update(buf, progress_frac=0.2)

    actor_diffs = [
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(t_full.actor.parameters(), t_acc.actor.parameters())
    ]
    critic_diffs = [
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(t_full.critic.parameters(), t_acc.critic.parameters())
    ]
    assert max(actor_diffs) < 1e-5, f"Actor grad_accum mismatch: {max(actor_diffs):.2e}"
    assert max(critic_diffs) < 1e-5, f"Critic grad_accum mismatch: {max(critic_diffs):.2e}"


def test_v3_scorecard_and_trajectory_summary() -> None:
    """Catching test: 5-gate Scorecard rejects high stuck_step_rate even if other 4 gates pass."""
    fail_stuck = evaluate_full_burn_scorecard(
        agg_wr=0.50, worst_p_wr=0.35, fire_rate=0.015, draw_rate=0.25, stuck_rate=0.18
    )
    assert not fail_stuck["pass_stuck"] and not fail_stuck["all_pass"]

    ok_all = evaluate_full_burn_scorecard(
        agg_wr=0.50, worst_p_wr=0.35, fire_rate=0.015, draw_rate=0.25, stuck_rate=0.02
    )
    assert ok_all["all_pass"]

    line = format_trajectory_row(
        ckpt_id="m4_u00150_deadbeef",
        agg_wr=0.50,
        worst_p_name="Flanker",
        worst_p_wr=0.35,
        fire_rate=0.015,
        draw_rate=0.25,
        stuck_rate=0.02,
        last_stats={"explained_variance": 0.62, "approx_kl": 0.008},
    )
    assert "M4_TRAJ" in line and "stk=0.0200" in line and "scorecard_pass=1" in line


def test_registry_and_promotion_gate() -> None:
    lo, hi = wilson_ci95(15.0, 20)
    assert 0.50 < lo < 0.75 < hi < 0.95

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
    g_missing = evaluate_promotion_gate(pass_metrics, prev_champion_wr=0.55)
    assert not g_missing["promoted"]
    g_pass = evaluate_promotion_gate(
        pass_metrics,
        prev_champion_wr=0.55,
        behavior_audit={"fire_utilization_rate": 0.25, "stuck_step_rate": 0.02},
    )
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


def test_v3_1_bc_illegal_target_masking() -> None:
    """Catching test: reproduces rule_bot.rs:132 illegal fire=1 when action_masks[25]==0.

    Without legal-target masking, CE on -1e9 masked logit explodes to ~2.5e8.
    With v3.1 per-head legal-target masking, loss stays finite (< 20.0), illegal_frac_fire
    is logged (~0.25), and max_loss_guard raises RuntimeError when breached.
    """
    torch.manual_seed(77)
    rng = np.random.default_rng(77)
    t_steps, n_envs, n_a = 12, 4, 2
    from training.models import (
        ACTION_MASK_DIM,
        ALLY_TOKEN_DIM,
        ENEMY_TOKEN_DIM,
        GLOBAL_DIM,
        MAX_ALLY_SLOTS,
        MAX_ENEMY_SLOTS,
        SELF_DIM,
        TERRAIN_DIM,
    )
    obs_buf = {
        "self_vec": rng.standard_normal((t_steps, n_envs, n_a, SELF_DIM)).astype(np.float32),
        "terrain": rng.standard_normal((t_steps, n_envs, n_a, TERRAIN_DIM)).astype(np.float32),
        "ally_tokens": rng.standard_normal((t_steps, n_envs, n_a, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)).astype(np.float32),
        "ally_mask": np.ones((t_steps, n_envs, n_a, MAX_ALLY_SLOTS), dtype=np.float32),
        "enemy_tokens": rng.standard_normal((t_steps, n_envs, n_a, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)).astype(np.float32),
        "enemy_mask": np.ones((t_steps, n_envs, n_a, MAX_ENEMY_SLOTS), dtype=np.float32),
        "global_vec": rng.standard_normal((t_steps, n_envs, n_a, GLOBAL_DIM)).astype(np.float32),
        "action_masks": np.ones((t_steps, n_envs, n_a, ACTION_MASK_DIM), dtype=np.float32),
    }
    obs_buf["self_vec"][..., 11] = 1.0
    actions_buf = np.zeros((t_steps, n_envs, n_a, 4), dtype=np.int64)
    actions_buf[..., 0] = rng.integers(0, 9, size=(t_steps, n_envs, n_a))
    actions_buf[..., 1] = rng.integers(0, 3, size=(t_steps, n_envs, n_a))
    actions_buf[..., 2] = rng.integers(0, 12, size=(t_steps, n_envs, n_a))
    actions_buf[..., 3] = 1
    # 25% of frames have fire masked out (reload/cooldown) while expert still emits fire=1
    obs_buf["action_masks"][0::4, :, :, 25] = 0.0
    dones_buf = np.zeros((t_steps, n_envs), dtype=np.float32)

    actor = TankActorNet(hidden_dim=64)
    st = bc_train_on_buffer(
        actor=actor,
        obs_buf=obs_buf,
        actions_buf=actions_buf,
        dones_buf=dones_buf,
        device=torch.device("cpu"),
        epochs=3,
        lr=1e-3,
        num_minibatches=2,
        chunk_len=6,
        max_loss_guard=1e4,
    )
    assert st["bc_loss_init"] < 20.0, f"Masked illegal target exploded BC loss: {st['bc_loss_init']}"
    assert st["bc_loss_final"] < 20.0
    assert abs(st["bc_illegal_frac_fire"] - 0.25) < 1e-6, st["bc_illegal_frac_fire"]
    assert st["bc_illegal_frac_move"] == 0.0
    assert 0.0 <= st["bc_acc_speed"] <= 1.0

    # Verify fail-fast guard raises RuntimeError when threshold is exceeded
    tripped = False
    try:
        bc_train_on_buffer(
            actor=TankActorNet(hidden_dim=64),
            obs_buf=obs_buf,
            actions_buf=actions_buf,
            dones_buf=dones_buf,
            device=torch.device("cpu"),
            epochs=1,
            max_loss_guard=0.01,
        )
    except RuntimeError:
        tripped = True
    assert tripped, "max_loss_guard failed to raise RuntimeError"


def test_v3_1_fail_fast_gates_and_manifest() -> None:
    """Catching test: 3-stage fail-fast gates & reproducible run_manifest.json."""
    assert check_post_bc_gate({"bc_loss_init": 3.5, "bc_loss_final": 1.2}) is None
    assert check_post_bc_gate({"bc_loss_init": 2.2e8, "bc_loss_final": 2.1e8}) is not None
    assert check_post_bc_gate({"bc_loss_init": float("nan"), "bc_loss_final": 1.0}) is not None

    assert check_u00000_gate({"stuck_step_rate": 0.04, "fire_utilization_rate": 0.025}) is None
    assert check_u00000_gate({"stuck_step_rate": 0.45, "fire_utilization_rate": 0.035}) is not None
    assert check_u00000_gate({"stuck_step_rate": 0.02, "fire_utilization_rate": 0.005}) is not None

    assert (
        check_midrun_pruner_gate(
            {"fire_utilization_rate": 0.012, "disabled_by_ammo_count": 2},
            {"explained_variance": 0.55},
        )
        is None
    )
    assert (
        check_midrun_pruner_gate(
            {"fire_utilization_rate": 0.001, "disabled_by_ammo_count": 0},
            {"explained_variance": 0.55},
        )
        is not None
    )
    assert (
        check_midrun_pruner_gate(
            {"fire_utilization_rate": 0.012, "disabled_by_ammo_count": 35},
            {"explained_variance": 0.55},
        )
        is not None
    )
    assert (
        check_midrun_pruner_gate(
            {"fire_utilization_rate": 0.012, "disabled_by_ammo_count": 0},
            {"explained_variance": -0.8},
        )
        is not None
    )

    with tempfile.TemporaryDirectory() as tmp:
        cfg = MAPPOConfig(num_envs=4, rollout_steps=8, hidden_dim=64)
        ns = argparse.Namespace(fail_fast_gates=True, bc_only=False, save_bc_ckpt=None, load_bc_ckpt=None)
        m_path = write_run_manifest(Path(tmp), "deadbeef", cfg, ns)
        assert m_path.is_file()
        data = json.loads(m_path.read_text(encoding="utf-8"))
        assert data["sim_commit"] == "deadbeef"
        assert data["fail_fast_gates"] is True
        assert "training/mappo.py" in data["code_sha256"]


def test_v3_1_live_ffi_bc_and_mappo() -> None:
    """End-to-end Live-FFI integration gate (real Rust libtank_ffi.so + BC + MAPPO + Gauntlet)."""
    from training.env_ffi import TankVexVecEnv
    from training.eval_gauntlet import evaluate_gauntlet
    from training.mappo import sample_masked_actions

    torch.manual_seed(123)
    np.random.seed(123)
    device = torch.device("cpu")
    cfg = MAPPOConfig(
        num_envs=4,
        rollout_steps=8,
        n_per_team=2,
        ppo_epochs=2,
        num_minibatches=2,
        bc_steps=16,
        bc_epochs=2,
        bc_seed=7001,
        critic_warmup_updates=1,
        hidden_dim=64,
    )
    actor = TankActorNet(hidden_dim=cfg.hidden_dim)
    critic = TankCentralCriticNet(hidden_dim=cfg.hidden_dim)
    trainer = MAPPOTrainer(actor, critic, cfg, device)

    vec = TankVexVecEnv(num_envs=cfg.num_envs)
    try:
        _, my_slots, my_rep_slot = build_team_slots(cfg.num_envs, cfg.n_per_team, mirror_teams=True)
        bc_obs, bc_acts, bc_dones = collect_bc_demos(vec, cfg, my_slots)
        bc_stats = bc_train_on_buffer(
            actor=trainer.actor,
            obs_buf=bc_obs,
            actions_buf=bc_acts,
            dones_buf=bc_dones,
            device=device,
            epochs=cfg.bc_epochs,
            lr=cfg.bc_lr,
            num_minibatches=cfg.num_minibatches,
            max_loss_guard=1e4,
        )
        assert bc_stats["bc_loss_init"] < 20.0, f"Live FFI BC loss_init exploded: {bc_stats}"
        assert bc_stats["bc_loss_final"] < 20.0, f"Live FFI BC loss_final exploded: {bc_stats}"

        buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.n_per_team, cfg.hidden_dim)
        obs, _ = vec.reset(seeds=[101, 102, 103, 104], n_per_team=cfg.n_per_team)
        h_state = torch.zeros((cfg.num_envs, cfg.n_per_team, cfg.hidden_dim), dtype=torch.float32)
        env_idx_1d = np.arange(cfg.num_envs, dtype=np.int64)
        for _ in range(cfg.rollout_steps):
            s_vec, ter, a_tok, a_msk, e_tok, e_msk, g_vec, act_msk = slice_team_obs(obs, my_slots)
            c_tok = obs["critic_tokens"]
            c_msk = obs["critic_mask"].astype(np.float32)
            c_glb = obs["global_vec"][env_idx_1d, my_rep_slot]
            with torch.no_grad():
                b_a = cfg.num_envs * cfg.n_per_team
                act_t, logp_t, _, h_next = sample_masked_actions(
                    trainer.actor,
                    {
                        "self_vec": torch.as_tensor(s_vec).reshape(b_a, -1),
                        "terrain": torch.as_tensor(ter).reshape(b_a, -1),
                        "ally_tokens": torch.as_tensor(a_tok).reshape(b_a, a_tok.shape[2], a_tok.shape[3]),
                        "ally_mask": torch.as_tensor(a_msk).reshape(b_a, -1),
                        "enemy_tokens": torch.as_tensor(e_tok).reshape(b_a, e_tok.shape[2], e_tok.shape[3]),
                        "enemy_mask": torch.as_tensor(e_msk).reshape(b_a, -1),
                        "global_vec": torch.as_tensor(g_vec).reshape(b_a, -1),
                        "action_masks": torch.as_tensor(act_msk).reshape(b_a, -1),
                    },
                    h_state.reshape(b_a, cfg.hidden_dim),
                )
                val_t = trainer.critic(
                    torch.as_tensor(c_tok), torch.as_tensor(c_msk), torch.as_tensor(c_glb)
                ).squeeze(-1)
            act_np = act_t.numpy().reshape(cfg.num_envs, cfg.n_per_team, 4)
            full_actions = np.zeros((cfg.num_envs, int(vec.envs[0].layout.max_tanks), 4), dtype=np.uint8)
            for ei, env in enumerate(vec.envs):
                full_actions[ei] = env.rule_bot_actions(personality_mode=1 + (ei % 4))
                full_actions[ei, my_slots[ei]] = act_np[ei].astype(np.uint8)
            next_obs, rew, dones, _ = vec.step(full_actions, ticks_per_step=6)
            buf.add(
                self_vec=s_vec,
                terrain=ter,
                ally_tokens=a_tok,
                ally_mask=a_msk,
                enemy_tokens=e_tok,
                enemy_mask=e_msk,
                global_vec=g_vec,
                action_masks=act_msk,
                h_in=h_state.numpy(),
                critic_tokens=c_tok,
                critic_mask=c_msk,
                critic_global=c_glb,
                actions=act_np,
                logp=logp_t.numpy().reshape(cfg.num_envs, cfg.n_per_team),
                r_win=rew["r_win"][env_idx_1d, my_rep_slot],
                r_hp=rew["r_hp"][env_idx_1d, my_rep_slot],
                r_ff=rew["r_ff"][env_idx_1d, my_rep_slot],
                values=val_t.numpy(),
                dones=dones.astype(np.float32),
            )
            h_state = h_next.reshape(cfg.num_envs, cfg.n_per_team, cfg.hidden_dim)
            obs = next_obs

        buf.compute_gae(np.zeros((cfg.num_envs,), dtype=np.float32), cfg.gamma, cfg.gae_lambda)
        st = trainer.update(buf, progress_frac=0.1)
        assert np.isfinite(st["value_loss"]) and np.isfinite(st["policy_loss"])

        metrics, audit, _ = evaluate_gauntlet(
            actor=trainer.actor,
            device=device,
            seeds=(1001,),
            n_per_team=cfg.n_per_team,
            batch_size=4,
        )
        assert 0.0 <= metrics["aggregate_win_rate"] <= 1.0
        assert 0.0 <= audit["stuck_step_rate"] <= 1.0

        rb_metrics, rb_audit, _ = evaluate_gauntlet(
            actor=None,
            device=device,
            seeds=(1001,),
            n_per_team=cfg.n_per_team,
            batch_size=4,
            rule_bot_personalities=(1,),
        )
        assert rb_metrics["eval_actor_mode"] == "rule_bot_1"
        assert 0.0 <= rb_metrics["aggregate_win_rate"] <= 1.0
        assert 0.0 <= rb_audit["stuck_step_rate"] <= 1.0
        assert "active_stuck_step_rate" in rb_audit
        assert 0.0 <= rb_audit["active_stuck_step_rate"] <= rb_audit["stuck_step_rate"] <= 1.0

        from training.train_m4_kaggle import run_batched_two_sided_screen

        sc = run_batched_two_sided_screen(
            trainer.actor,
            None,
            device,
            n_per_team=cfg.n_per_team,
            seeds=(9201,),
        )
        assert sc["games"] == 2 and (sc["wins"] + sc["losses"] + sc["draws"]) == 2
        assert sc["avg_dur_s"] > 0.0
    finally:
        vec.close()


def test_v3_2_bc_personalities_and_eval_controls() -> None:
    """Catching test: v3.2 BC personality parser, locked eval defaults, and obs schema version."""
    import inspect
    from training.env_ffi import EXPECTED_OBS_SCHEMA_VERSION
    from training.eval_gauntlet import evaluate_gauntlet

    assert parse_bc_personalities("1,2,3,4") == (1, 2, 3, 4)
    assert parse_bc_personalities("1") == (1,)
    assert parse_bc_personalities("1,2") == (1, 2)
    assert parse_bc_personalities(" 2 , 1 , 2 ") == (2, 1)
    for bad in ("", "0", "5", "1,5", "abc"):
        failed = False
        try:
            parse_bc_personalities(bad)
        except ValueError:
            failed = True
        assert failed, f"Expected ValueError for invalid bc_personalities={bad!r}"

    sig = inspect.signature(evaluate_gauntlet)
    assert sig.parameters["deterministic"].default is True
    assert sig.parameters["phase_id"].default == 2.0
    assert sig.parameters["ff_weight"].default == 1.0
    assert EXPECTED_OBS_SCHEMA_VERSION == 13, f"Expected v1.3 (13), got {EXPECTED_OBS_SCHEMA_VERSION}"


def test_v3_3_expert_floor_and_bc_coverage() -> None:
    """Catching test: v3.3 tick-0 3x3 map*comp coverage, BC phase2/ff1.0, and evaluate_gauntlet signature."""
    import inspect
    from training.eval_gauntlet import HET_2V2_COMPS, evaluate_gauntlet
    from training.train_m4_kaggle import (
        ACTION_MASK_DIM,
        ALLY_TOKEN_DIM,
        ENEMY_TOKEN_DIM,
        GLOBAL_DIM,
        MAX_ALLY_SLOTS,
        MAX_ENEMY_SLOTS,
        SELF_DIM,
        TERRAIN_DIM,
        collect_bc_demos,
    )

    # 1) Verify collect_bc_demos spreads all 9 (map_id, comp_mode) pairs at tick 0 with phase_id=2.0, ff_weight=1.0
    reset_log: List[Tuple[int, int, float, float]] = []

    def _dummy_obs() -> Dict[str, np.ndarray]:
        return {
            "self_vec": np.zeros((20, SELF_DIM), dtype=np.float32),
            "terrain": np.zeros((20, TERRAIN_DIM), dtype=np.float32),
            "ally_tokens": np.zeros((20, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM), dtype=np.float32),
            "ally_mask": np.zeros((20, MAX_ALLY_SLOTS), dtype=np.uint8),
            "enemy_tokens": np.zeros((20, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM), dtype=np.float32),
            "enemy_mask": np.zeros((20, MAX_ENEMY_SLOTS), dtype=np.uint8),
            "global_vec": np.zeros((20, GLOBAL_DIM), dtype=np.float32),
            "action_masks": np.ones((20, ACTION_MASK_DIM), dtype=np.uint8),
        }

    class _FakeEnv:
        def reset(self, *, seed, map_id, comp_mode, n_per_team, phase_id, ff_weight, opponent):
            reset_log.append((int(map_id), int(comp_mode), float(phase_id), float(ff_weight)))
            return _dummy_obs(), {}

        def rule_bot_actions(self, personality_mode=1):
            return np.zeros((20, 4), dtype=np.uint8)

    class _FakeVec:
        def __init__(self, n: int):
            self.envs = [_FakeEnv() for _ in range(n)]

        def step(self, full_actions, ticks_per_step=6):
            obs = {k: np.stack([_dummy_obs()[k] for _ in self.envs], axis=0) for k in _dummy_obs()}
            dones = np.zeros((len(self.envs),), dtype=np.bool_)
            dones[0] = True
            return obs, {}, dones, [{} for _ in self.envs]

    cfg = MAPPOConfig(num_envs=9, n_per_team=2, bc_steps=2, bc_seed=7001, ff_weight=0.5)
    _, my_slots, _ = build_team_slots(9, 2, mirror_teams=True)
    collect_bc_demos(_FakeVec(9), cfg, my_slots, bc_personalities=(1,), bc_phase_id=2.0, bc_ff_weight=1.0)
    init_pairs = {(m, c) for m, c, _, _ in reset_log[:9]}
    expected_pairs = {(m, c) for m in (0, 1, 2) for c, _ in HET_2V2_COMPS}
    assert init_pairs == expected_pairs, f"Tick-0 BC coverage mismatch: {init_pairs} != {expected_pairs}"
    assert all(ph == 2.0 and ff == 1.0 for _, _, ph, ff in reset_log), f"BC phase/ff mismatch: {reset_log}"

    # 2) Verify evaluate_gauntlet signature
    sig = inspect.signature(evaluate_gauntlet)
    assert "rule_bot_personalities" in sig.parameters
    assert sig.parameters["rule_bot_personalities"].default is None


def test_v3_4_mappo_alignment_and_bc_brawler_lock() -> None:
    import inspect
    from training.eval_gauntlet import HET_2V2_COMPS
    from training.mappo import SELF_DIM

    # 1) check_u00000_gate max_stuck=0.25 (0.2092 PASS, 0.26 FAIL)
    sig_gate = inspect.signature(check_u00000_gate)
    assert sig_gate.parameters["max_stuck"].default == 0.25
    assert check_u00000_gate({"stuck_step_rate": 0.2092, "fire_utilization_rate": 0.0179}) is None
    assert check_u00000_gate({"stuck_step_rate": 0.26, "fire_utilization_rate": 0.0179}) is not None

    # 2) reset_mappo_rollout_envs tick-0 3x3 (map_id, comp_mode) coverage with phase_id=2.0, ff_weight=1.0
    reset_log: List[Tuple[int, int, float, float, str]] = []

    class _FakeEnv:
        def reset(self, *, seed, map_id, comp_mode, n_per_team, phase_id, ff_weight, opponent):
            reset_log.append((int(map_id), int(comp_mode), float(phase_id), float(ff_weight), str(opponent)))
            return {"self_vec": np.zeros((2 * n_per_team, SELF_DIM), dtype=np.float32)}, {}

    class _FakeVec:
        def __init__(self, n: int) -> None:
            self.envs = [_FakeEnv() for _ in range(n)]

    cfg = MAPPOConfig(num_envs=9, n_per_team=2, ff_weight=0.5)
    seeds = [42000 + i for i in range(9)]
    env_p = [1 + (i % 4) for i in range(9)]
    obs = reset_mappo_rollout_envs(_FakeVec(9), cfg, seeds, env_p)
    assert obs["self_vec"].shape == (9, 4, SELF_DIM)
    init_pairs = {(m, c) for m, c, _, _, _ in reset_log}
    expected_pairs = {(m, c) for m in (0, 1, 2) for c, _ in HET_2V2_COMPS}
    assert init_pairs == expected_pairs, f"Tick-0 MAPPO coverage mismatch: {init_pairs} != {expected_pairs}"
    assert all(ph == 2.0 and ff == 1.0 for _, _, ph, ff, _ in reset_log), f"MAPPO phase/ff mismatch: {reset_log}"

    # 3) Verify train_m4_kaggle.py uses reset_mappo_rollout_envs & phase_id=2.0/ff_weight=1.0 on auto-reset
    train_src = (REPO_ROOT / "training" / "train_m4_kaggle.py").read_text(encoding="utf-8")
    assert "obs = reset_mappo_rollout_envs(" in train_src
    assert "phase_id=1.0" not in train_src


def test_v3_4_1_bc_recipe_lock_and_ff_manifest() -> None:
    import inspect
    import sys
    from training.train_m4_kaggle import parse_args as train_parse_args

    # 1) check_u00000_gate max_stuck stays locked at 0.25
    assert inspect.signature(check_u00000_gate).parameters["max_stuck"].default == 0.25

    # 2) cfg.ff_weight CLI default is 1.0 (consistent with MAPPO env reset ff_weight=1.0)
    old_argv = sys.argv
    try:
        sys.argv = ["train_m4_kaggle.py"]
        parsed = train_parse_args()
        assert parsed.ff_weight == 1.0, f"Expected ff_weight=1.0, got {parsed.ff_weight}"
    finally:
        sys.argv = old_argv


def test_v3_6_active_stuck_penalty_and_dual_slot4() -> None:
    from training.train_m4_kaggle import compute_active_stuck_penalty

    # 1) Unit test compute_active_stuck_penalty:
    # Env 0: 2 alive agents, 1 active-stuck (sv16=1, move_dir=2) + 1 stopped (sv16=1, move_dir=8) -> frac = 0.5
    # Env 1: 1 alive active-stuck + 1 dead active-stuck (sv11=0) -> frac = 1.0 / 1 = 1.0 (not 2/10)
    sv = np.zeros((2, 2, 23), dtype=np.float32)
    sv[:, :, 11] = 1.0  # alive
    sv[1, 1, 11] = 0.0  # dead
    sv[:, :, 16] = 1.0  # stuck
    move_dirs = np.array([[2, 8], [3, 3]], dtype=np.int64)
    ep_acc = np.zeros(2, dtype=np.float32)

    r_stk, cap_hit = compute_active_stuck_penalty(sv, move_dirs, ep_acc, weight=0.0002, cap=0.0003)
    assert np.isclose(r_stk[0], -0.0001, atol=1e-7), r_stk
    assert np.isclose(r_stk[1], -0.0002, atol=1e-7), r_stk
    assert not cap_hit[0] and not cap_hit[1]

    # Step 2: Env 1 hits cap 0.0003 (only 0.0001 remaining)
    r_stk2, cap_hit2 = compute_active_stuck_penalty(sv, move_dirs, ep_acc, weight=0.0002, cap=0.0003)
    assert np.isclose(r_stk2[0], -0.0001, atol=1e-7), r_stk2
    assert np.isclose(r_stk2[1], -0.0001, atol=1e-7), r_stk2
    assert not cap_hit2[0] and cap_hit2[1]

    # Step 3: Env 1 is capped -> 0.0 penalty
    r_stk3, cap_hit3 = compute_active_stuck_penalty(sv, move_dirs, ep_acc, weight=0.0002, cap=0.0003)
    assert np.isclose(r_stk3[1], 0.0, atol=1e-9), r_stk3
    assert cap_hit3[1]

    # Reset ep_acc[1] on done -> penalty resumes
    ep_acc[1] = 0.0
    r_stk4, cap_hit4 = compute_active_stuck_penalty(sv, move_dirs, ep_acc, weight=0.0002, cap=0.0003)
    assert np.isclose(r_stk4[1], -0.0002, atol=1e-7), r_stk4
    assert not cap_hit4[1]

    # Zero weight -> zero penalty
    r_zero, cap_zero = compute_active_stuck_penalty(sv, move_dirs, np.zeros(2, dtype=np.float32), weight=0.0, cap=0.05)
    assert np.all(r_zero == 0.0) and not np.any(cap_zero)

    # Stage 1 threshold sv[16] > 0.2 (~9 ticks): 0.25 triggers, 0.15 does not
    sv_thr = sv.copy()
    sv_thr[0, :, 16] = 0.25
    sv_thr[1, :, 16] = 0.15
    r_thr, _ = compute_active_stuck_penalty(sv_thr, move_dirs, np.zeros(2, dtype=np.float32), weight=0.002, cap=0.30)
    assert np.isclose(r_thr[0], -0.001, atol=1e-7), r_thr
    assert np.isclose(r_thr[1], 0.0, atol=1e-9), r_thr


def test_batch_a_python_rl_and_eval_fixes() -> None:
    from training.train_m4_kaggle import canonicalize_critic_tokens

    # 1) Disabled tank must be excluded from active_mask in models.py and RolloutBuffer
    cfg = MAPPOConfig(num_envs=2, n_per_team=2, rollout_steps=2, hidden_dim=64)
    actor = TankActorNet(hidden_dim=64)
    sv = torch.zeros((2, 23), dtype=torch.float32)
    sv[:, 11] = 1.0  # alive
    sv[1, 12] = 1.0  # tank 1 disabled
    _, amask, _ = actor.encode_obs(
        sv,
        torch.zeros((2, 17)),
        torch.zeros((2, 9, 15)),
        torch.zeros((2, 9)),
        torch.zeros((2, 10, 17)),
        torch.zeros((2, 10)),
        torch.zeros((2, 7)),
    )
    assert float(amask[0, 0]) == 1.0 and float(amask[1, 0]) == 0.0, f"Disabled tank not excluded: {amask}"

    # 2) Centralized Critic perspective canonicalization for mirror_teams=True (feature 14 = team, feature 0 = x_mm)
    c_tok = np.zeros((2, 4, 20), dtype=np.float32)
    c_tok[:, :, 0] = np.array([[0.25, 0.75, 0.30, 0.80], [0.25, 0.75, 0.30, 0.80]], dtype=np.float32)
    c_tok[:, :, 14] = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float32)
    c_msk = np.ones((2, 4), dtype=np.float32)
    env_teams = np.array([0, 1], dtype=np.int64)
    canon = canonicalize_critic_tokens(c_tok, c_msk, env_teams)
    assert np.allclose(canon[0, :, 0], [0.25, 0.75, 0.30, 0.80]), "x_mm feature 0 must not be flipped"
    assert np.allclose(canon[1, :, 0], [0.25, 0.75, 0.30, 0.80]), "x_mm feature 0 must not be flipped"
    assert np.allclose(canon[0, :, 14], [0.0, 1.0, 0.0, 1.0])
    assert np.allclose(canon[1, :, 14], [1.0, 0.0, 1.0, 0.0])

    # 3) eval_gauntlet.py decouples map_id and comp_mode to cover all 9 pairs
    pairs = set()
    for pi in range(4):
        for si in range(4):
            pairs.add((si % 3, (si // 3 + pi) % 3))
    assert len(pairs) == 9, f"Expected all 9 (map, comp) pairs, got {len(pairs)}: {pairs}"

    # 4) Promotion gate & mid-run pruner enforce 5-gate behavior (fire/draw/stuck)
    from training.registry import evaluate_promotion_gate
    from training.train_m4_kaggle import check_midrun_pruner_gate
    import inspect

    fake_metrics = {
        "aggregate_win_rate": 0.75,
        "draw_rate": 0.05,
        "per_personality": {"Brawler": {"win_rate": 0.70}},
    }
    bad_stuck_gate = evaluate_promotion_gate(
        fake_metrics,
        behavior_audit={"fire_utilization_rate": 0.20, "stuck_step_rate": 0.35},
    )
    assert not bad_stuck_gate["promoted"] and not bad_stuck_gate["pass_stuck"]
    good_gate = evaluate_promotion_gate(
        fake_metrics,
        behavior_audit={"fire_utilization_rate": 0.20, "stuck_step_rate": 0.02},
    )
    assert good_gate["promoted"] and good_gate["pass_fire"] and good_gate["pass_draw"] and good_gate["pass_stuck"]

    prune_reason = check_midrun_pruner_gate(
        {"fire_utilization_rate": 0.10, "disabled_by_ammo_count": 0, "stuck_step_rate": 0.50},
        {"explained_variance": 0.5},
    )
    assert prune_reason is not None and "stuck=" in prune_reason

    # 5) export_onnx accepts trained actor/checkpoint_path (no longer hardcoded random weights)
    import ast

    onnx_src = (Path(__file__).resolve().parent / "export_onnx.py").read_text(encoding="utf-8")
    tree = ast.parse(onnx_src)
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "export_and_benchmark"
    )
    arg_names = [a.arg for a in fn.args.args]
    assert "actor" in arg_names and "checkpoint_path" in arg_names, f"Missing args: {arg_names}"


def test_patch_minimal_1_pointer_counts_and_strict_kl() -> None:
    """Catching tests for Patch Minimal #1: pointer target_slot equivariance, normalized counts, strict masked KL-BC."""
    from training.mappo import strict_masked_kl_divergence
    from training.models import (
        ACTION_MASK_DIM,
        ALLY_TOKEN_DIM,
        CRITIC_TOKEN_DIM,
        ENEMY_TOKEN_DIM,
        GLOBAL_DIM,
        HEAD_DIMS,
        MAX_ALLY_SLOTS,
        MAX_ENEMY_SLOTS,
        SELF_DIM,
        TERRAIN_DIM,
    )

    torch.manual_seed(1234)
    actor = TankActorNet(entity_dim=48, hidden_dim=128)
    actor.eval()
    critic = TankCentralCriticNet(entity_dim=64, hidden_dim=128)
    critic.eval()

    # 1) Permutation equivariance of pointer target_slot head (swapping enemy slot 0 <-> 4)
    b = 2
    sv = torch.randn(b, SELF_DIM)
    sv[:, 11] = 1.0
    sv[:, 12] = 0.0
    ter = torch.randn(b, TERRAIN_DIM)
    at = torch.randn(b, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)
    am = torch.zeros(b, MAX_ALLY_SLOTS)
    am[:, :3] = 1.0
    et = torch.randn(b, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)
    em = torch.zeros(b, MAX_ENEMY_SLOTS)
    em[:, 0] = 1.0
    em[:, 4] = 1.0
    gv = torch.randn(b, GLOBAL_DIM)
    h0 = torch.randn(b, 128)

    m1, s1, t1, f1, _ = actor(sv, ter, at, am, et, em, gv, h0)
    et_swap = et.clone()
    et_swap[:, 0], et_swap[:, 4] = et[:, 4].clone(), et[:, 0].clone()
    em_swap = em.clone()
    em_swap[:, 0], em_swap[:, 4] = em[:, 4].clone(), em[:, 0].clone()
    m2, s2, t2, f2, _ = actor(sv, ter, at, am, et_swap, em_swap, gv, h0)

    assert torch.allclose(m1, m2, atol=1e-5), "move_logits must be enemy-slot permutation invariant"
    assert torch.allclose(s1, s2, atol=1e-5), "speed_logits must be enemy-slot permutation invariant"
    assert torch.allclose(f1, f2, atol=1e-5), "fire_logits must be enemy-slot permutation invariant"
    assert torch.allclose(t1[:, 10:], t2[:, 10:], atol=1e-5), "special target slots 10..11 must be invariant"
    assert torch.allclose(t1[:, 0], t2[:, 4], atol=1e-5) and torch.allclose(t1[:, 4], t2[:, 0], atol=1e-5), (
        "pointer target_logits[0..9] must be permutation-equivariant"
    )

    # 2) Normalized count sensitivity (1 identical enemy vs 5 identical enemies: same mean & max, different count)
    one_tok = torch.randn(1, 1, ENEMY_TOKEN_DIM)
    et_1 = torch.zeros(1, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)
    et_1[:, 0:1] = one_tok
    em_1 = torch.zeros(1, MAX_ENEMY_SLOTS)
    em_1[:, 0] = 1.0
    et_5 = torch.zeros(1, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)
    et_5[:, 0:5] = one_tok
    em_5 = torch.zeros(1, MAX_ENEMY_SLOTS)
    em_5[:, 0:5] = 1.0
    m_c1, _, _, _, _ = actor(sv[:1], ter[:1], at[:1], am[:1], et_1, em_1, gv[:1], h0[:1])
    m_c5, _, _, _, _ = actor(sv[:1], ter[:1], at[:1], am[:1], et_5, em_5, gv[:1], h0[:1])
    assert not torch.allclose(m_c1, m_c5, atol=1e-5), "actor must distinguish 1 vs 5 identical enemies via count"

    one_ctok = torch.randn(1, 1, CRITIC_TOKEN_DIM)
    ct_2 = torch.zeros(1, 20, CRITIC_TOKEN_DIM)
    ct_2[:, 0:2] = one_ctok
    cm_2 = torch.zeros(1, 20)
    cm_2[:, 0:2] = 1.0
    ct_10 = torch.zeros(1, 20, CRITIC_TOKEN_DIM)
    ct_10[:, 0:10] = one_ctok
    cm_10 = torch.zeros(1, 20)
    cm_10[:, 0:10] = 1.0
    v_2 = critic(ct_2, cm_2, gv[:1])
    v_10 = critic(ct_10, cm_10, gv[:1])
    assert not torch.allclose(v_2, v_10, atol=1e-5), "critic must distinguish 2 vs 10 identical tanks via count"

    # 3) Strict masked KL-BC: mutating illegal-slot logits by +-1e6 must have ZERO effect on KL or grad
    cur = tuple(torch.randn(4, d, requires_grad=True) for d in HEAD_DIMS)
    ref = tuple(torch.randn(4, d) for d in HEAD_DIMS)
    mask = torch.ones(4, ACTION_MASK_DIM)
    # Mark enemy slots 2..9 (offsets 14..21 in action_masks) as illegal
    mask[:, 14:22] = 0.0
    kl_base = strict_masked_kl_divergence(cur, ref, mask)
    ref_mut = list(ref)
    ref_mut[2] = ref[2].clone()
    ref_mut[2][:, 2:10] += 1e6
    cur_mut = list(cur)
    cur_mut[2] = cur[2].detach().clone()
    cur_mut[2][:, 2:10] -= 1e6
    cur_mut[2].requires_grad_(True)
    kl_mut = strict_masked_kl_divergence(tuple(cur_mut), tuple(ref_mut), mask)
    assert torch.allclose(kl_base, kl_mut, atol=1e-6), f"illegal slots leaked into KL: {kl_base} vs {kl_mut}"
    kl_mut.sum().backward()
    assert cur_mut[2].grad is not None and torch.all(cur_mut[2].grad[:, 2:10] == 0.0), (
        "illegal target slots must have exact zero gradient in strict_masked_kl_divergence"
    )


def test_pfsp_stratified_and_resume_lr() -> None:
    """Catching tests for PFSPTracker (EMA alpha=0.05, w=(1-wr)^1.5+0.05, hard floor 2 env/p) & resume LR."""
    from training.train_m4_kaggle import PFSPTracker

    pfsp = PFSPTracker(alpha=0.05, power=1.5, eps=0.05, min_envs_per_p=2)
    # Record 20 losses vs Flanker (2), 20 wins vs Brawler (1)
    for _ in range(20):
        pfsp.record_episode(2, won=False)
        pfsp.record_episode(1, won=True)
    w = pfsp.weights()
    assert w[1] > w[0] * 3.0, f"PFSP must heavily prioritize low-WR Flanker over high-WR Brawler: {w}"

    # Verify hard-floor invariant (>= 2 envs per personality) across 500 resamples on 16 envs
    rng = np.random.default_rng(123)
    envs = [1 + (i % 4) for i in range(16)]
    for step in range(500):
        idx = step % 16
        envs[idx] = pfsp.sample_next(envs, idx, rng)
        for p in (1, 2, 3, 4):
            assert envs.count(p) >= 2, f"Hard floor violated at step {step}: p={p} count={envs.count(p)} envs={envs}"

    # Verify resume LR override pattern works on MAPPOTrainer optimizers
    cfg_orig = MAPPOConfig(actor_lr=1e-4, critic_lr=5e-4, hidden_dim=128)
    t1 = MAPPOTrainer(TankActorNet(hidden_dim=128), TankCentralCriticNet(hidden_dim=128), cfg_orig, torch.device("cpu"))
    sd = t1.state_dict()
    cfg_res = MAPPOConfig(actor_lr=5e-5, critic_lr=2.5e-4, hidden_dim=128)
    t2 = MAPPOTrainer(TankActorNet(hidden_dim=128), TankCentralCriticNet(hidden_dim=128), cfg_res, torch.device("cpu"))
    t2.load_state_dict(sd)
    for pg in t2.actor_opt.param_groups:
        pg["lr"] = cfg_res.actor_lr
    assert abs(t2.actor_opt.param_groups[0]["lr"] - 5e-5) < 1e-12


def test_league_lite_pool_and_dual_team_slots() -> None:
    """Catching tests for LeagueLitePool (4 frozen + 2 self + 2 RuleBot, snapshot WR gate >= 0.60)."""
    from training.train_m4_kaggle import LeagueLitePool

    actor = TankActorNet(hidden_dim=128)
    pool = LeagueLitePool(
        num_envs=8,
        initial_actor=actor,
        device=torch.device("cpu"),
        frozen_envs=4,
        self_envs=2,
        rulebot_envs=2,
        snapshot_wr_gate=0.60,
    )
    assert pool.roles.count("frozen") == 4
    assert pool.roles.count("self") == 2
    assert pool.roles.count("rulebot") == 2
    assert len(pool.snapshots) == 1

    # Below gate (5/10 = 0.50 < 0.60) -> do NOT add snapshot
    for i in range(10):
        pool.record_pool_episode(won=(i < 5))
    added, wr = pool.maybe_add_snapshot(actor)
    assert not added and abs(wr - 0.50) < 1e-6 and len(pool.snapshots) == 1

    # At/above gate (7/10 = 0.70 >= 0.60) -> add frozen snapshot
    for i in range(10):
        pool.record_pool_episode(won=(i < 7))
    added2, wr2 = pool.maybe_add_snapshot(actor)
    assert added2 and abs(wr2 - 0.70) < 1e-6 and len(pool.snapshots) == 2



def test_post_screen_ranking_and_cli() -> None:
    """Catching test: post-screen ranking skips warmup when post-warmup exists & CLI defaults stay off."""
    import sys
    from training.train_m4_kaggle import parse_args as train_parse_args, rank_screen_candidates

    old_argv = sys.argv
    try:
        sys.argv = ["train_m4_kaggle.py"]
        parsed = train_parse_args()
        assert parsed.post_screen_top_k == 0
        assert parsed.post_screen_best_out is None
    finally:
        sys.argv = old_argv

    recs = [
        {"step": 12, "ckpt_id": "u12", "agg_wr": 0.90, "worst_p": 0.80, "vs_u200_wr": 0.0, "mirror_draw": 0.5, "vs_u200_draw": 0.8},
        {"step": 24, "ckpt_id": "u24", "agg_wr": 0.85, "worst_p": 0.65, "vs_u200_wr": 0.75, "mirror_draw": 0.0, "vs_u200_draw": 0.25},
        {"step": 36, "ckpt_id": "u36", "agg_wr": 0.72, "worst_p": 0.35, "vs_u200_wr": 0.0, "mirror_draw": 0.75, "vs_u200_draw": 0.75},
    ]
    top2 = rank_screen_candidates(recs, warmup_updates=12, top_k=2)
    assert [r["ckpt_id"] for r in top2] == ["u24", "u36"], top2
    assert rank_screen_candidates(recs, warmup_updates=12, top_k=0) == []


def test_v2_c2_arch_tbptt_valuenorm_and_mixed_league() -> None:
    """Catching tests for TankVex v2.0 C2 (GRU 256 + e64 + LayerNorm + 4H CrossAttn + Critic 256 Attn + TBPTT + ValueNorm)."""
    from training.models import (
        ACTION_MASK_DIM,
        ALLY_TOKEN_DIM,
        CRITIC_TOKEN_DIM,
        ENEMY_TOKEN_DIM,
        GLOBAL_DIM,
        MAX_ALLY_SLOTS,
        MAX_ENEMY_SLOTS,
        SELF_DIM,
        TERRAIN_DIM,
    )
    from training.train_m4_kaggle import LeagueLitePool

    torch.manual_seed(123)
    actor = TankActorNet(
        entity_dim=64,
        hidden_dim=256,
        use_cross_attn=True,
        attn_heads=4,
        entity_layer_norm=True,
    )
    critic = TankCentralCriticNet(
        entity_dim=64,
        hidden_dim=256,
        use_attn=True,
        attn_heads=4,
    )
    actor.eval()

    # 1. Sequence parity + 0-ally/0-enemy/dead-tank zero-NaN guard
    t_len, batch = 8, 4
    sv = torch.randn(t_len, batch, SELF_DIM)
    sv[:, :, 11] = 1.0
    sv[:, :, 12] = 0.0
    sv[4:, 2, 11] = 0.0
    ter = torch.rand(t_len, batch, TERRAIN_DIM)
    at = torch.randn(t_len, batch, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)
    am = torch.ones(t_len, batch, MAX_ALLY_SLOTS)
    am[2, 1, :] = 0.0
    et = torch.randn(t_len, batch, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)
    em = torch.ones(t_len, batch, MAX_ENEMY_SLOTS)
    em[3, 0, :] = 0.0
    gv = torch.randn(t_len, batch, GLOBAL_DIM)
    dones = torch.zeros(t_len, batch)
    dones[4, :] = 1.0
    h0 = torch.randn(batch, 256)

    with torch.no_grad():
        ms, ss, ts, fs, h_seq = actor.forward_sequence(sv, ter, at, am, et, em, gv, h0, dones)
        h = h0.clone()
        m_list, t_list = [], []
        for t in range(t_len):
            if t > 0:
                h = h * (1.0 - dones[t - 1]).unsqueeze(-1)
            m, _, tg, _, h = actor(sv[t], ter[t], at[t], am[t], et[t], em[t], gv[t], h)
            m_list.append(m)
            t_list.append(tg)
        assert (ms - torch.stack(m_list)).abs().max().item() < 1e-5
        assert (ts - torch.stack(t_list)).abs().max().item() < 1e-5
        assert (h_seq - h).abs().max().item() < 1e-5
        assert h_seq[2].abs().max().item() == 0.0

    # 2. Mixed-arch LeagueLitePool (v1 H=128 + v2 C2 H=256) via from_state_dict
    v1_actor = TankActorNet(hidden_dim=128)
    v1_reloaded = TankActorNet.from_state_dict(v1_actor.state_dict())
    v2_reloaded = TankActorNet.from_state_dict(actor.state_dict())
    assert v1_reloaded.hidden_dim == 128 and not v1_reloaded.use_cross_attn
    assert v2_reloaded.hidden_dim == 256 and v2_reloaded.use_cross_attn and v2_reloaded.entity_layer_norm
    pool = LeagueLitePool(num_envs=8, initial_actor=v1_reloaded, device=torch.device("cpu"))
    pool.add_snapshot(v2_reloaded)
    assert pool.snapshots[0].hidden_dim == 128 and pool.snapshots[1].hidden_dim == 256

    # 3. Truncated BPTT (divisible=16 & non-divisible=14) + fix_value_norm=True
    for r_steps in (16, 14):
        cfg = MAPPOConfig(
            num_envs=4,
            rollout_steps=r_steps,
            n_per_team=2,
            ppo_epochs=2,
            num_minibatches=2,
            critic_warmup_updates=0,
            hidden_dim=256,
            entity_dim=64,
            use_cross_attn=True,
            attn_heads=4,
            entity_layer_norm=True,
            critic_entity_dim=64,
            critic_hidden_dim=256,
            critic_use_attn=True,
            bptt_chunk_len=8,
            fix_value_norm=True,
            normalize_advantages=False,
            critic_ortho_init=True,
        )
        tr = MAPPOTrainer(
            TankActorNet(entity_dim=64, hidden_dim=256, use_cross_attn=True, attn_heads=4, entity_layer_norm=True),
            TankCentralCriticNet(entity_dim=64, hidden_dim=256, use_attn=True, attn_heads=4),
            cfg,
            torch.device("cpu"),
        )
        buf = RolloutBuffer(r_steps, 4, 2, 256)
        rng = np.random.default_rng(11)
        for t in range(r_steps):
            sv_np = rng.standard_normal((4, 2, SELF_DIM)).astype(np.float32)
            sv_np[:, :, 11] = 1.0
            sv_np[:, :, 12] = 0.0
            buf.add(
                self_vec=sv_np,
                terrain=rng.random((4, 2, TERRAIN_DIM)).astype(np.float32),
                ally_tokens=rng.standard_normal((4, 2, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)).astype(np.float32),
                ally_mask=np.ones((4, 2, MAX_ALLY_SLOTS), dtype=np.float32),
                enemy_tokens=rng.standard_normal((4, 2, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)).astype(np.float32),
                enemy_mask=np.ones((4, 2, MAX_ENEMY_SLOTS), dtype=np.float32),
                global_vec=rng.standard_normal((4, 2, GLOBAL_DIM)).astype(np.float32),
                action_masks=np.ones((4, 2, ACTION_MASK_DIM), dtype=np.float32),
                h_in=rng.standard_normal((4, 2, 256)).astype(np.float32) * 0.1,
                critic_tokens=rng.standard_normal((4, 20, CRITIC_TOKEN_DIM)).astype(np.float32),
                critic_mask=np.ones((4, 20), dtype=np.float32),
                critic_global=rng.standard_normal((4, GLOBAL_DIM)).astype(np.float32),
                actions=np.zeros((4, 2, 4), dtype=np.int64),
                logp=np.full((4, 2), -2.0, dtype=np.float32),
                r_win=np.full((4,), 10.0, dtype=np.float32),
                r_hp=np.zeros((4,), dtype=np.float32),
                r_ff=np.zeros((4,), dtype=np.float32),
                values=np.full((4,), 50.0, dtype=np.float32),
                dones=(np.ones((4,), dtype=np.float32) if t == 7 else np.zeros((4,), dtype=np.float32)),
            )
        buf.compute_gae(np.full((4,), 50.0, dtype=np.float32), cfg.gamma, cfg.gae_lambda)
        stats = tr.update(buf, progress_frac=0.1)
        assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
        assert stats["actor_grad_norm"] > 0.0 and stats["critic_grad_norm"] > 0.0
        with torch.no_grad():
            raw_v = tr.critic(
                torch.as_tensor(buf.critic_tokens[0]),
                torch.as_tensor(buf.critic_mask[0]),
                torch.as_tensor(buf.critic_global[0]),
            ).squeeze(-1)
            denorm_v = tr.predict_value(
                torch.as_tensor(buf.critic_tokens[0]),
                torch.as_tensor(buf.critic_mask[0]),
                torch.as_tensor(buf.critic_global[0]),
            )
            assert (denorm_v - (raw_v * tr.ret_norm.std + tr.ret_norm.mean)).abs().max().item() < 1e-4



def test_v2_1_autopilot_and_relay() -> None:
    """Verifies opt-in Auto-Pilot Pillars 1-3, 2-sided entropy ceiling/floor, and state round-trip."""
    import torch
    from training.mappo import MAPPOConfig, MAPPOTrainer, RolloutBuffer
    from training.models import TankActorNet, TankCentralCriticNet

    device = torch.device("cpu")
    cfg = MAPPOConfig(
        num_envs=2,
        rollout_steps=8,
        n_per_team=2,
        ppo_epochs=3,
        num_minibatches=1,
        critic_warmup_updates=0,
        post_warmup_updates=0,
        actor_lr=1.4e-4,
        critic_lr=5.6e-4,
        entropy_start=0.001,
        entropy_end=0.0003,
        hidden_dim=64,
        entity_dim=32,
        use_cross_attn=True,
        attn_heads=2,
        entity_layer_norm=True,
        critic_entity_dim=32,
        critic_hidden_dim=64,
        critic_use_attn=True,
        bptt_chunk_len=4,
        fix_value_norm=True,
        normalize_advantages=False,
        auto_pilot=True,
        target_kl_per_head=0.0006,
        auto_lr_min=3e-5,
        auto_lr_max=2.5e-4,
        auto_ent_min=1e-4,
        auto_ent_max=0.002,
    )
    actor = TankActorNet(
        entity_dim=32, hidden_dim=64, use_cross_attn=True, attn_heads=2, entity_layer_norm=True
    )
    critic = TankCentralCriticNet(entity_dim=32, hidden_dim=64, use_attn=True, attn_heads=2)
    trainer = MAPPOTrainer(actor, critic, cfg, device)

    buf = RolloutBuffer(steps=8, num_envs=2, n_agents=2, hidden_dim=64)
    rng = np.random.default_rng(123)
    for _ in range(8):
        sv = rng.standard_normal(buf.self_vec.shape[1:]).astype(np.float32)
        sv[..., 11] = 1.0
        sv[..., 12] = 0.0
        ter = rng.standard_normal(buf.terrain.shape[1:]).astype(np.float32)
        at = rng.standard_normal(buf.ally_tokens.shape[1:]).astype(np.float32)
        am = np.ones(buf.ally_mask.shape[1:], dtype=np.float32)
        et = rng.standard_normal(buf.enemy_tokens.shape[1:]).astype(np.float32)
        em = np.ones(buf.enemy_mask.shape[1:], dtype=np.float32)
        gv = rng.standard_normal(buf.global_vec.shape[1:]).astype(np.float32)
        actm = np.ones(buf.action_masks.shape[1:], dtype=np.float32)
        hin = np.zeros(buf.h_in.shape[1:], dtype=np.float32)
        ctok = rng.standard_normal(buf.critic_tokens.shape[1:]).astype(np.float32)
        cmsk = np.ones(buf.critic_mask.shape[1:], dtype=np.float32)
        cglb = rng.standard_normal(buf.critic_global.shape[1:]).astype(np.float32)
        acts = np.zeros(buf.actions.shape[1:], dtype=np.int64)
        logp = np.full(buf.logp.shape[1:], -5.0, dtype=np.float32)
        r_w = rng.uniform(-0.01, 0.01, size=(2,)).astype(np.float32)
        r_h = np.zeros((2,), dtype=np.float32)
        r_f = np.zeros((2,), dtype=np.float32)
        val = np.zeros((2,), dtype=np.float32)
        dn = np.zeros((2,), dtype=np.float32)
        buf.add(sv, ter, at, am, et, em, gv, actm, hin, ctok, cmsk, cglb, acts, logp, r_w, r_h, r_f, val, dn)
    buf.compute_gae(np.zeros((2,), dtype=np.float32), cfg.gamma, cfg.gae_lambda)

    st = trainer.update(buf, progress_frac=0.1)
    assert "actor_lr" in st and "kl_per_head" in st and "early_stopped" in st
    assert cfg.auto_lr_min <= trainer.current_actor_lr <= cfg.auto_lr_max
    # Random init actor has high entropy (> 0.55 ratio / > 2.2 total), so ceiling guard must cut ent_coef
    assert trainer.current_ent_coef < 0.001, f"Expected entropy ceiling cut, got {trainer.current_ent_coef}"
    assert cfg.auto_ent_min <= trainer.current_ent_coef <= cfg.auto_ent_max

    # Verify full atomic state_dict round-trip (Auto-Pilot state + Adam moments)
    sd = trainer.state_dict()
    assert "auto_pilot_state" in sd
    saved_lr = trainer.current_actor_lr
    saved_ec = trainer.current_ent_coef
    trainer.current_actor_lr = 9.9e-5
    trainer.current_ent_coef = 0.0019
    trainer.load_state_dict(sd)
    assert abs(trainer.current_actor_lr - saved_lr) < 1e-12
    assert abs(trainer.current_ent_coef - saved_ec) < 1e-12
    assert abs(trainer.actor_opt.param_groups[0]["lr"] - saved_lr) < 1e-12

    # Verify new CLI flags parse cleanly
    from training.train_m4_kaggle import parse_args
    import sys
    old_argv = sys.argv
    try:
        sys.argv = [
            "train_m4_kaggle.py", "--auto-pilot", "--target-kl-per-head", "0.0006",
            "--max-wall-minutes", "55", "--relay-dir", "/tmp/test_relay",
        ]
        pa = parse_args()
        assert pa.auto_pilot is True
        assert abs(pa.target_kl_per_head - 0.0006) < 1e-9
        assert abs(pa.max_wall_minutes - 55.0) < 1e-9
        assert pa.relay_dir == "/tmp/test_relay"
    finally:
        sys.argv = old_argv


def test_step16_hflip_involution_geometry_and_20v20_procedural_onnx() -> None:
    """STEP_16 gate: HFlip involution, geometric X-mirror equivalence, 20v20 procedural PPO + gauntlet + ONNX parity."""
    import copy
    import math
    import tempfile

    from training.env_ffi import TankVexVecEnv
    from training.eval_gauntlet import evaluate_gauntlet
    from training.mappo import (
        apply_horizontal_flip_actions,
        apply_horizontal_flip_obs_and_actions,
        sample_masked_actions,
    )
    from training.models import (
        ACTION_MASK_DIM,
        ALLY_TOKEN_DIM,
        CRITIC_TOKEN_DIM,
        ENEMY_TOKEN_DIM,
        GLOBAL_DIM,
        MAX_ALLY_SLOTS,
        MAX_ENEMY_SLOTS,
        SELF_DIM,
        TERRAIN_DIM,
        count_parameters,
    )

    rng = np.random.default_rng(1616)

    # (a) Exact involution hflip(hflip(obs, mask, act)) == (obs, mask, act) to 1e-6
    sv = rng.uniform(-1.0, 1.0, size=(2, 20, SELF_DIM)).astype(np.float32)
    sv[..., 0] = rng.uniform(0.0, 1.0, size=(2, 20)).astype(np.float32)
    ter = rng.uniform(0.0, 1.0, size=(2, 20, TERRAIN_DIM)).astype(np.float32)
    at = rng.uniform(-1.0, 1.0, size=(2, 20, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)).astype(np.float32)
    et = rng.uniform(-1.0, 1.0, size=(2, 20, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)).astype(np.float32)
    am = rng.integers(0, 2, size=(2, 20, ACTION_MASK_DIM)).astype(np.float32)
    ct = rng.uniform(-1.0, 1.0, size=(2, 40, CRITIC_TOKEN_DIM)).astype(np.float32)
    cm = np.ones((2, 40), dtype=np.float32)
    cm[:, 30:] = 0.0
    ct[:, 30:, :] = 0.0
    act = np.stack(
        [
            rng.integers(0, 9, size=(2, 20)),
            rng.integers(0, 3, size=(2, 20)),
            rng.integers(0, 12, size=(2, 20)),
            rng.integers(0, 2, size=(2, 20)),
        ],
        axis=-1,
    ).astype(np.int64)

    f1 = apply_horizontal_flip_obs_and_actions(sv, ter, at, et, am, ct, cm, act)
    f2 = apply_horizontal_flip_obs_and_actions(
        f1["self_vec"],
        f1["terrain"],
        f1["ally_tokens"],
        f1["enemy_tokens"],
        f1["action_masks"],
        f1["critic_tokens"],
        cm,
        f1["actions"],
    )
    assert np.max(np.abs(f2["self_vec"] - sv)) < 1e-6
    assert np.max(np.abs(f2["terrain"] - ter)) < 1e-6
    assert np.max(np.abs(f2["ally_tokens"] - at)) < 1e-6
    assert np.max(np.abs(f2["enemy_tokens"] - et)) < 1e-6
    assert np.max(np.abs(f2["action_masks"] - am)) < 1e-6
    assert np.max(np.abs(f2["critic_tokens"] - ct)) < 1e-6
    assert np.array_equal(f2["actions"], act)
    assert np.array_equal(apply_horizontal_flip_actions(apply_horizontal_flip_actions(act)), act)
    # Inactive padded critic tokens stay exact 0.0
    assert float(np.abs(f1["critic_tokens"][:, 30:, :]).max()) == 0.0

    # (b) Geometric equivalence against a true X-mirrored 2D state
    def _build_geom_obs(mx: float, my: float, hull: float, turret: float, ax: float, ay: float, ahull: float, ex: float, ey: float, ehull: float):
        sv_g = np.zeros((1, SELF_DIM), dtype=np.float32)
        sv_g[0, 0] = mx
        sv_g[0, 1] = my
        sv_g[0, 2] = math.cos(hull)
        sv_g[0, 3] = math.sin(hull)
        sv_g[0, 4] = math.cos(turret)
        sv_g[0, 5] = math.sin(turret)
        diff = ((turret - hull + math.pi) % (2.0 * math.pi)) - math.pi
        sv_g[0, 6] = diff / math.pi

        ter_g = np.zeros((1, TERRAIN_DIM), dtype=np.float32)
        for d in range(8):
            ang = hull + d * (math.pi / 4.0)
            # Synthetic distance to vertical wall x=0 or x=1
            cx = math.cos(ang)
            if abs(cx) < 1e-6:
                dist_x = 1.0
            elif cx > 0:
                dist_x = (1.0 - mx) / cx
            else:
                dist_x = -mx / cx
            ter_g[0, 2 * d] = min(1.0, dist_x)
            ter_g[0, 2 * d + 1] = max(0.0, 1.0 - dist_x)

        at_g = np.zeros((1, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM), dtype=np.float32)
        dx_a, dy_a = ax - mx, ay - my
        at_g[0, 0, 0] = dx_a * math.cos(hull) + dy_a * math.sin(hull)
        at_g[0, 0, 1] = -dx_a * math.sin(hull) + dy_a * math.cos(hull)
        at_g[0, 0, 2] = math.hypot(dx_a, dy_a)
        at_g[0, 0, 3] = math.cos(ahull)
        at_g[0, 0, 4] = math.sin(ahull)

        et_g = np.zeros((1, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM), dtype=np.float32)
        dx_e, dy_e = ex - mx, ey - my
        et_g[0, 0, 0] = dx_e * math.cos(hull) + dy_e * math.sin(hull)
        et_g[0, 0, 1] = -dx_e * math.sin(hull) + dy_e * math.cos(hull)
        et_g[0, 0, 2] = math.hypot(dx_e, dy_e)
        et_g[0, 0, 6] = math.cos(ehull)
        et_g[0, 0, 7] = math.sin(ehull)

        ct_g = np.zeros((1, 40, CRITIC_TOKEN_DIM), dtype=np.float32)
        ct_g[0, 0, :6] = [mx, my, math.cos(hull), math.sin(hull), math.cos(turret), math.sin(turret)]
        cm_g = np.zeros((1, 40), dtype=np.float32)
        cm_g[0, 0] = 1.0
        am_g = np.ones((1, ACTION_MASK_DIM), dtype=np.float32)
        return sv_g, ter_g, at_g, et_g, am_g, ct_g, cm_g

    orig = _build_geom_obs(0.27, 0.35, 0.62, 1.15, 0.41, 0.58, -0.4, 0.72, 0.81, 2.3)
    mirr = _build_geom_obs(
        1.0 - 0.27, 0.35, math.pi - 0.62, math.pi - 1.15,
        1.0 - 0.41, 0.58, math.pi - (-0.4),
        1.0 - 0.72, 0.81, math.pi - 2.3,
    )
    fl_orig = apply_horizontal_flip_obs_and_actions(*orig)
    assert np.max(np.abs(fl_orig["self_vec"] - mirr[0])) < 1e-5
    assert np.max(np.abs(fl_orig["terrain"] - mirr[1])) < 1e-5
    assert np.max(np.abs(fl_orig["ally_tokens"] - mirr[2])) < 1e-5
    assert np.max(np.abs(fl_orig["enemy_tokens"] - mirr[3])) < 1e-5
    assert np.max(np.abs(fl_orig["critic_tokens"] - mirr[5])) < 1e-5

    # (c) 20v20 (n_per_team=20, map_id=3 procedural) rollout + PPO update + eval_gauntlet + ONNX parity
    actor_c2 = TankActorNet(
        entity_dim=64, hidden_dim=256, use_cross_attn=True, attn_heads=4, entity_layer_norm=True
    )
    assert count_parameters(actor_c2)["total"] == 565_648
    critic_c2 = TankCentralCriticNet(entity_dim=64, hidden_dim=256, use_attn=True, attn_heads=4)

    # Verify CentralCritic accepts [B, 40, CRITIC_TOKEN_DIM] and loads weights cleanly with strict=True
    c_sd = copy.deepcopy(critic_c2.state_dict())
    critic_c2_reloaded = TankCentralCriticNet(entity_dim=64, hidden_dim=256, use_attn=True, attn_heads=4)
    critic_c2_reloaded.load_state_dict(c_sd, strict=True)
    with torch.no_grad():
        v40 = critic_c2_reloaded(
            torch.zeros((2, 40, CRITIC_TOKEN_DIM)),
            torch.ones((2, 40)),
            torch.zeros((2, GLOBAL_DIM)),
        )
    assert v40.shape == (2, 1) and torch.isfinite(v40).all()

    if default_lib_path(REPO_ROOT).exists():
        cfg = MAPPOConfig(
            num_envs=2,
            n_per_team=20,
            rollout_steps=4,
            ppo_epochs=1,
            num_minibatches=1,
            entity_dim=64,
            hidden_dim=256,
            use_cross_attn=True,
            entity_layer_norm=True,
            critic_use_attn=True,
            critic_hidden_dim=256,
            critic_warmup_updates=0,
        )
        trainer = MAPPOTrainer(actor_c2, critic_c2, cfg, torch.device("cpu"))
        vec = TankVexVecEnv(num_envs=2, map_ids=[3, 3])
        try:
            max_tanks = int(vec.envs[0].layout.max_tanks)
            assert max_tanks == 100
            buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.n_per_team, cfg.hidden_dim, max_tanks=max_tanks)
            env_teams, my_slots, my_rep_slot = build_team_slots(2, 20, mirror_teams=True)
            obs, infos = vec.reset(seeds=[901, 902], map_ids=[3, 3], comp_mode=0, n_per_team=20)
            assert infos[0]["active_tanks"] == 40 and infos[0]["metadata"].map_id == "procedural_1500m"
            h_state = torch.zeros((2, 20, 256), dtype=torch.float32)
            env_idx_1d = np.arange(2, dtype=np.int64)
            for _ in range(cfg.rollout_steps):
                s_vec, ter, a_tok, a_msk, e_tok, e_msk, g_vec, act_msk = slice_team_obs(obs, my_slots)
                c_msk = obs["critic_mask"].astype(np.float32)
                c_tok = obs["critic_tokens"].copy()
                # Flip env 1 to test HFlip coherence inside rollout
                fl = apply_horizontal_flip_obs_and_actions(
                    s_vec[1], ter[1], a_tok[1], e_tok[1], act_msk[1], c_tok[1], c_msk[1]
                )
                s_vec[1], ter[1], a_tok[1], e_tok[1], act_msk[1], c_tok[1] = (
                    fl["self_vec"], fl["terrain"], fl["ally_tokens"], fl["enemy_tokens"], fl["action_masks"], fl["critic_tokens"]
                )
                c_glb = obs["global_vec"][env_idx_1d, my_rep_slot]
                with torch.no_grad():
                    b_a = 2 * 20
                    act_t, logp_t, _, h_next = sample_masked_actions(
                        trainer.actor,
                        {
                            "self_vec": torch.as_tensor(s_vec).reshape(b_a, -1),
                            "terrain": torch.as_tensor(ter).reshape(b_a, -1),
                            "ally_tokens": torch.as_tensor(a_tok).reshape(b_a, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM),
                            "ally_mask": torch.as_tensor(a_msk).reshape(b_a, -1),
                            "enemy_tokens": torch.as_tensor(e_tok).reshape(b_a, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM),
                            "enemy_mask": torch.as_tensor(e_msk).reshape(b_a, -1),
                            "global_vec": torch.as_tensor(g_vec).reshape(b_a, -1),
                            "action_masks": torch.as_tensor(act_msk).reshape(b_a, -1),
                        },
                        h_state.reshape(b_a, 256),
                    )
                    val_t = trainer.predict_value(
                        torch.as_tensor(c_tok), torch.as_tensor(c_msk), torch.as_tensor(c_glb)
                    )
                act_np = act_t.numpy().reshape(2, 20, 4)
                env_act = act_np.astype(np.uint8)
                env_act[1] = apply_horizontal_flip_actions(env_act[1])
                full_actions = np.zeros((2, max_tanks, 4), dtype=np.uint8)
                for ei, env in enumerate(vec.envs):
                    full_actions[ei] = env.rule_bot_actions(personality_mode=1)
                    full_actions[ei, my_slots[ei]] = env_act[ei]
                next_obs, rew, dones, _ = vec.step(full_actions, ticks_per_step=6)
                buf.add(
                    self_vec=s_vec, terrain=ter, ally_tokens=a_tok, ally_mask=a_msk,
                    enemy_tokens=e_tok, enemy_mask=e_msk, global_vec=g_vec, action_masks=act_msk,
                    h_in=h_state.numpy(), critic_tokens=c_tok, critic_mask=c_msk, critic_global=c_glb,
                    actions=act_np, logp=logp_t.numpy().reshape(2, 20),
                    r_win=rew["r_win"][env_idx_1d, my_rep_slot],
                    r_hp=rew["r_hp"][env_idx_1d, my_rep_slot],
                    r_ff=rew["r_ff"][env_idx_1d, my_rep_slot],
                    values=val_t.numpy(), dones=dones.astype(np.float32),
                )
                h_state = h_next.reshape(2, 20, 256)
                obs = next_obs
            buf.compute_gae(np.zeros((2,), dtype=np.float32), cfg.gamma, cfg.gae_lambda)
            st = trainer.update(buf, progress_frac=0.1)
            assert np.isfinite(st["value_loss"]) and np.isfinite(st["policy_loss"])

            # Gauntlet smoke at 20v20 with wall_lt50m_pct telemetry
            metrics, audit, _ = evaluate_gauntlet(
                actor=trainer.actor,
                device=torch.device("cpu"),
                seeds=(1001,),
                n_per_team=20,
                batch_size=4,
            )
            assert metrics["n_per_team"] == 20
            assert "wall_lt50m_pct" in audit and 0.0 <= audit["wall_lt50m_pct"] <= 100.0
        finally:
            vec.close()

        # ONNX export parity check (max_abs_diff < 1e-4 & 100% argmax match)
        import onnxruntime as ort
        from training.export_onnx import export_and_benchmark, make_dummy_inputs

        with tempfile.TemporaryDirectory() as tmpd:
            onnx_p = Path(tmpd) / "tank_actor_c2_b20.onnx"
            res = export_and_benchmark(onnx_p, batch_size=20, iters=5, warmup=2, actor=trainer.actor)
            assert res["max_abs_diff"] < 1e-4
            sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
            dummy = make_dummy_inputs(batch_size=20, hidden_dim=256)
            in_names = ["self_vec", "terrain", "ally_tokens", "ally_mask", "enemy_tokens", "enemy_mask", "global_vec", "h_in"]
            out_names = ["move_logits", "speed_logits", "target_logits", "fire_logits", "h_out"]
            with torch.no_grad():
                pt_outs = [t.numpy() for t in trainer.actor.eval()(*dummy)]
            ort_outs = sess.run(out_names, {n: t.numpy() for n, t in zip(in_names, dummy)})
            for hi in range(4):
                assert np.array_equal(np.argmax(pt_outs[hi], axis=-1), np.argmax(ort_outs[hi], axis=-1)), (
                    f"ONNX argmax mismatch on head {hi}"
                )


def main() -> None:
    p = argparse.ArgumentParser(description="TankVex M4 Smoke & Live-FFI Gate")
    p.add_argument("--require-live-ffi", action="store_true")
    args = p.parse_args()

    test_forward_sequence_parity()
    test_bc_warmstart_and_config()
    test_mirrored_team_slots()
    test_mappo_warmup_and_layer0_telemetry()
    test_v3_kl_bc_anchor_and_decay()
    test_v3_critic_ortho_init_and_unclipped_vf()
    test_v3_grad_accum_equivalence()
    test_v3_scorecard_and_trajectory_summary()
    test_registry_and_promotion_gate()
    test_v3_1_bc_illegal_target_masking()
    test_v3_1_fail_fast_gates_and_manifest()
    test_v3_2_bc_personalities_and_eval_controls()
    test_v3_3_expert_floor_and_bc_coverage()
    test_v3_4_mappo_alignment_and_bc_brawler_lock()
    test_v3_4_1_bc_recipe_lock_and_ff_manifest()
    test_v3_6_active_stuck_penalty_and_dual_slot4()
    test_batch_a_python_rl_and_eval_fixes()
    test_patch_minimal_1_pointer_counts_and_strict_kl()
    test_pfsp_stratified_and_resume_lr()
    test_league_lite_pool_and_dual_team_slots()
    test_post_screen_ranking_and_cli()
    test_v2_c2_arch_tbptt_valuenorm_and_mixed_league()
    test_v2_1_autopilot_and_relay()
    test_step16_hflip_involution_geometry_and_20v20_procedural_onnx()

    has_lib = default_lib_path(REPO_ROOT).exists()
    live_ffi_ok = False
    if has_lib or args.require_live_ffi:
        if not has_lib:
            raise FileNotFoundError(
                f"--require-live-ffi set but missing {default_lib_path(REPO_ROOT)}. "
                "Run `cargo build --release -p tank_ffi` first."
            )
        test_v3_1_live_ffi_bc_and_mappo()
        live_ffi_ok = True

    print(
        "M4_SMOKE_PASS seq_parity=ok bc_warmstart=ok mirror_slots=ok "
        "v3_telemetry=ok v3_klbc=ok v3_critic=ok v3_gradacc=ok v3_scorecard=ok "
        f"v3_1_bc_mask=ok v3_1_gates=ok v3_2_ablation=ok v3_3_expert_cov=ok v3_4_align=ok v3_4_1_bc_lock=ok v3_6_stuck_pen=ok batch_a=ok patch_m1=ok pfsp=ok league_lite=ok v2_c2=ok autopilot_relay=ok step16=ok live_ffi={int(live_ffi_ok)} ffi_cdylib_present={has_lib}"
    )


if __name__ == "__main__":
    main()
