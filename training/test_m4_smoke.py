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

import copy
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
    evaluate_full_burn_scorecard,
    format_trajectory_row,
    slice_team_obs,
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
    test_mappo_warmup_and_layer0_telemetry()
    test_v3_kl_bc_anchor_and_decay()
    test_v3_critic_ortho_init_and_unclipped_vf()
    test_v3_grad_accum_equivalence()
    test_v3_scorecard_and_trajectory_summary()
    test_registry_and_promotion_gate()
    has_lib = default_lib_path(REPO_ROOT).exists()
    print(
        "M4_SMOKE_PASS seq_parity=ok bc_warmstart=ok mirror_slots=ok "
        f"v3_telemetry=ok v3_klbc=ok v3_critic=ok v3_gradacc=ok v3_scorecard=ok ffi_cdylib_present={has_lib}"
    )


if __name__ == "__main__":
    main()
