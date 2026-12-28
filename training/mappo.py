"""TankVex M4 CTDE MAPPO Trainer (Locked Contract v3 — Telemetry + Isolated Stabilization).

Implements:
- Shared fog-safe GRU Actor (`TankActorNet`) + Training-only Centralized Critic (`TankCentralCriticNet`)
- Optional short BC warm-start (`bc_train_on_buffer`) as weight initialization
- Optional Baker VPT KL-to-frozen-BC anchor with linear decay (`kl_bc_start -> kl_bc_end`)
- Optional Critic stability mode (`critic_ortho_init` + unclipped VF via `value_clip_eps=0.0`)
- Optional full-batch gradient accumulation (`grad_accum_full_batch=True`, exact `minibatch=1` equiv)
- Layer 0 diagnostic telemetry: `explained_variance`, `approx_kl`, `clip_frac`, `vf_clip_frac`,
  `actor_grad_norm`, `critic_grad_norm`, `kl_bc`, `kl_bc_coef`
- Vectorized `[T*B]` pre-encoding before GRUCell loop for fast CUDA throughput
- GAE (lambda=0.95, gamma=0.997 per 5 Hz decision step, rollout_steps=256 for long-horizon credit)
- Strict 4-head action masking and dead-tank gradient masking
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence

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
    TankActorNet,
    TankCentralCriticNet,
)


@dataclass
class MAPPOConfig:
    num_envs: int = 32
    rollout_steps: int = 256
    n_per_team: int = 2
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    ppo_epochs: int = 6
    num_minibatches: int = 4  # Split along env dimension to preserve GRU sequence
    actor_lr: float = 1e-4
    critic_lr: float = 5e-4
    entropy_start: float = 0.01
    entropy_end: float = 0.003
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    critic_warmup_updates: int = 15
    post_warmup_actor_lr_scale: float = 0.5
    post_warmup_updates: int = 10
    ff_weight: float = 0.5
    draw_penalty: float = 0.30
    bc_steps: int = 0
    bc_epochs: int = 0
    bc_lr: float = 1e-3
    bc_seed: int = 7001
    mirror_teams: bool = True
    hidden_dim: int = 128
    seed: int = 42
    # v3 isolated stabilization interventions (all default OFF = exact v2 Control)
    kl_bc_start: float = 0.0
    kl_bc_end: float = 0.0
    kl_bc_decay_end_update: int = 120
    critic_ortho_init: bool = False
    grad_accum_full_batch: bool = False
    normalize_advantages: bool = True
    # v2.0 C2 architecture & training upgrades (all default OFF = exact v1 compatibility)
    entity_dim: int = 48
    use_cross_attn: bool = False
    attn_heads: int = 4
    entity_layer_norm: bool = False
    critic_entity_dim: int = 64
    critic_hidden_dim: int = 128
    critic_use_attn: bool = False
    bptt_chunk_len: int = 0
    fix_value_norm: bool = False
    # v2.1 opt-in Auto-Pilot 4-Layer Guards (all default OFF = exact v2.0 C2 behavior)
    auto_pilot: bool = False
    target_kl_per_head: float = 0.0006
    auto_lr_min: float = 3e-5
    auto_lr_max: float = 2.5e-4
    auto_lr_factor: float = 1.2
    auto_critic_lr_ratio: float = 4.0
    kl_early_stop_mult: float = 2.5
    auto_ent_min: float = 1e-4
    auto_ent_max: float = 0.002
    auto_ent_floor_ratio: float = 0.15
    auto_ent_ceil_ratio: float = 0.55
    auto_ent_total_ceil: float = 2.2

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def init_critic_orthogonal(
    critic: TankCentralCriticNet,
    hidden_gain: float = math.sqrt(2.0),
    out_gain: float = 0.01,
) -> None:
    """Applies orthogonal initialization (sqrt(2) hidden, 0.01 output head, zero bias) to Critic."""
    out_layer = critic.value_head[-1]
    for mod in critic.modules():
        if isinstance(mod, nn.Linear):
            gain = out_gain if mod is out_layer else hidden_gain
            nn.init.orthogonal_(mod.weight, gain=gain)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


class RunningMeanStd:
    """Welford running mean/variance normalizer for value target stabilization."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        flat = np.asarray(x, dtype=np.float64).ravel()
        if flat.size == 0:
            return
        batch_mean = float(np.mean(flat))
        batch_var = float(np.var(flat))
        batch_count = float(flat.size)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = max(m2 / tot_count, 1e-6)
        self.count = tot_count

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var + 1e-8))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    def state_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: Dict[str, float]) -> None:
        self.mean = float(d["mean"])
        self.var = float(d["var"])
        self.count = float(d["count"])


def multi_head_distributions(
    logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    action_masks: torch.Tensor,
) -> Tuple[Categorical, Categorical, Categorical, Categorical]:
    masked = TankActorNet.apply_action_masks(logits, action_masks)
    return (
        Categorical(logits=masked[0]),
        Categorical(logits=masked[1]),
        Categorical(logits=masked[2]),
        Categorical(logits=masked[3]),
    )


def strict_masked_kl_divergence(
    cur_logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ref_logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    action_masks: torch.Tensor,
) -> torch.Tensor:
    """Computes KL(cur || ref) strictly over legal actions with explicit zeroing of illegal slots."""
    masked_cur = TankActorNet.apply_action_masks(cur_logits, action_masks)
    masked_ref = TankActorNet.apply_action_masks(ref_logits, action_masks)
    splits = torch.split(action_masks, HEAD_DIMS, dim=-1)
    total_kl = torch.zeros(cur_logits[0].shape[:-1], dtype=cur_logits[0].dtype, device=cur_logits[0].device)
    for lg_c, lg_r, mk in zip(masked_cur, masked_ref, splits):
        valid = mk > 0.5
        log_p_c = torch.log_softmax(lg_c, dim=-1)
        log_p_r = torch.log_softmax(lg_r, dim=-1)
        p_c = torch.softmax(lg_c, dim=-1)
        term = torch.where(valid, p_c * (log_p_c - log_p_r), torch.zeros_like(p_c))
        total_kl = total_kl + term.sum(dim=-1)
    return torch.clamp(total_kl, min=0.0)


def sample_masked_actions(
    actor: TankActorNet,
    obs_batch: Dict[str, torch.Tensor],
    h_in: torch.Tensor,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs actor forward over [B, ...] tank batch and returns (actions[B,4], logp[B], ent[B], h_out)."""
    m_lg, s_lg, t_lg, f_lg, h_out = actor(
        obs_batch["self_vec"],
        obs_batch["terrain"],
        obs_batch["ally_tokens"],
        obs_batch["ally_mask"],
        obs_batch["enemy_tokens"],
        obs_batch["enemy_mask"],
        obs_batch["global_vec"],
        h_in,
    )
    dists = multi_head_distributions((m_lg, s_lg, t_lg, f_lg), obs_batch["action_masks"])
    if deterministic:
        acts = [d.probs.argmax(dim=-1) for d in dists]
    else:
        acts = [d.sample() for d in dists]
    logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
    ent = sum(d.entropy() for d in dists)
    actions = torch.stack(acts, dim=-1)  # [B, 4]
    return actions, logp, ent, h_out


def bc_train_on_buffer(
    actor: TankActorNet,
    obs_buf: Dict[str, np.ndarray],
    actions_buf: np.ndarray,
    dones_buf: np.ndarray,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1e-3,
    num_minibatches: int = 4,
    chunk_len: int = 64,
    max_grad_norm: float = 0.5,
    max_loss_guard: float = 1e4,
) -> Dict[str, float]:
    """Supervised Behavioral Cloning warm-start (weight initialization; optional frozen KL anchor).

    Trains `actor` via truncated-BPTT `forward_sequence` with strict 4-head action masking,
    alive-only AND per-head legal-target masking (preventing -1e9 masked-logit CE explosion when
    an expert emits an action masked out by reload/cooldown), plus a mandatory fail-fast guard
    if loss is non-finite or exceeds `max_loss_guard`.
    """
    t_total, num_envs, n_agents = actions_buf.shape[:3]
    if t_total <= 0 or epochs <= 0:
        return {
            "bc_loss_init": 0.0,
            "bc_loss_final": 0.0,
            "bc_acc_move": 0.0,
            "bc_acc_speed": 0.0,
            "bc_acc_target": 0.0,
            "bc_acc_fire": 0.0,
            "bc_illegal_frac_move": 0.0,
            "bc_illegal_frac_speed": 0.0,
            "bc_illegal_frac_target": 0.0,
            "bc_illegal_frac_fire": 0.0,
        }

    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    env_indices = np.arange(num_envs)
    mb_envs = max(1, num_envs // max(1, num_minibatches))
    c_len = max(1, min(chunk_len, t_total))

    loss_init = 0.0
    loss_final = 0.0
    acc_heads = [0.0, 0.0, 0.0, 0.0]
    illegal_fracs = [0.0, 0.0, 0.0, 0.0]

    for ep in range(epochs):
        np.random.shuffle(env_indices)
        ep_losses: List[float] = []
        ep_ok = [0.0, 0.0, 0.0, 0.0]
        ep_legal = [0.0, 0.0, 0.0, 0.0]
        ep_illegal = [0.0, 0.0, 0.0, 0.0]
        ep_alive = 0.0

        for start in range(0, num_envs, mb_envs):
            e_idx = env_indices[start : start + mb_envs]
            if e_idx.size == 0:
                continue
            b_e = e_idx.size
            b_agents = b_e * n_agents
            h = torch.zeros((b_agents, actor.hidden_dim), dtype=torch.float32, device=device)

            for t0 in range(0, t_total, c_len):
                t1 = min(t0 + c_len, t_total)
                t_c = t1 - t0

                s_v = torch.as_tensor(obs_buf["self_vec"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, SELF_DIM
                )
                ter = torch.as_tensor(obs_buf["terrain"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, TERRAIN_DIM
                )
                a_t = torch.as_tensor(obs_buf["ally_tokens"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM
                )
                a_m = torch.as_tensor(obs_buf["ally_mask"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, MAX_ALLY_SLOTS
                )
                e_t = torch.as_tensor(obs_buf["enemy_tokens"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM
                )
                e_m = torch.as_tensor(obs_buf["enemy_mask"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, MAX_ENEMY_SLOTS
                )
                g_v = torch.as_tensor(obs_buf["global_vec"][t0:t1, e_idx], device=device).reshape(
                    t_c, b_agents, GLOBAL_DIM
                )
                am = torch.as_tensor(obs_buf["action_masks"][t0:t1, e_idx], device=device).reshape(
                    t_c * b_agents, ACTION_MASK_DIM
                )
                act_t = torch.as_tensor(
                    actions_buf[t0:t1, e_idx], dtype=torch.long, device=device
                ).reshape(t_c * b_agents, 4)
                dones_c = (
                    torch.as_tensor(dones_buf[t0:t1, e_idx], dtype=torch.float32, device=device)
                    .unsqueeze(-1)
                    .expand(t_c, b_e, n_agents)
                    .reshape(t_c, b_agents)
                )

                m_lg, s_lg, t_lg, f_lg, h_next = actor.forward_sequence(
                    s_v, ter, a_t, a_m, e_t, e_m, g_v, h, dones_c
                )
                h = (h_next * (1.0 - dones_c[-1]).unsqueeze(-1)).detach()

                alive_idx = s_v[:, :, 11].reshape(-1) > 0.5
                if not bool(alive_idx.any()):
                    continue

                flat_logits = (
                    m_lg.reshape(t_c * b_agents, -1)[alive_idx],
                    s_lg.reshape(t_c * b_agents, -1)[alive_idx],
                    t_lg.reshape(t_c * b_agents, -1)[alive_idx],
                    f_lg.reshape(t_c * b_agents, -1)[alive_idx],
                )
                am_alive = am[alive_idx]
                masked = TankActorNet.apply_action_masks(flat_logits, am_alive)
                targets = act_t[alive_idx]
                head_masks = torch.split(am_alive, HEAD_DIMS, dim=-1)

                loss: Optional[torch.Tensor] = None
                n_alive_chunk = float(targets.shape[0])
                ep_alive += n_alive_chunk

                for hi in range(4):
                    tgt_i = targets[:, hi]
                    legal_i = head_masks[hi].gather(-1, tgt_i.unsqueeze(-1)).squeeze(-1) > 0.5
                    n_leg = float(legal_i.sum().item())
                    ep_legal[hi] += n_leg
                    ep_illegal[hi] += n_alive_chunk - n_leg
                    if n_leg > 0.0:
                        head_loss = F.cross_entropy(masked[hi][legal_i], tgt_i[legal_i])
                        loss = head_loss if loss is None else (loss + head_loss)
                        with torch.no_grad():
                            ep_ok[hi] += float(
                                (masked[hi][legal_i].argmax(dim=-1) == tgt_i[legal_i]).sum().item()
                            )

                if loss is None:
                    continue

                loss_val = float(loss.item())
                if not math.isfinite(loss_val) or (
                    max_loss_guard > 0.0 and loss_val > max_loss_guard
                ):
                    raise RuntimeError(
                        f"BC fail-fast guard triggered at epoch={ep}: loss={loss_val:.4f} "
                        f"(limit={max_loss_guard:.1f}). Check action mask vs expert target alignment."
                    )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                opt.step()

                ep_losses.append(loss_val)

        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if ep == 0:
            loss_init = mean_loss
        loss_final = mean_loss
        for hi in range(4):
            acc_heads[hi] = (ep_ok[hi] / ep_legal[hi]) if ep_legal[hi] > 0.0 else 0.0
            illegal_fracs[hi] = (ep_illegal[hi] / ep_alive) if ep_alive > 0.0 else 0.0

    return {
        "bc_loss_init": loss_init,
        "bc_loss_final": loss_final,
        "bc_acc_move": acc_heads[0],
        "bc_acc_speed": acc_heads[1],
        "bc_acc_target": acc_heads[2],
        "bc_acc_fire": acc_heads[3],
        "bc_illegal_frac_move": illegal_fracs[0],
        "bc_illegal_frac_speed": illegal_fracs[1],
        "bc_illegal_frac_target": illegal_fracs[2],
        "bc_illegal_frac_fire": illegal_fracs[3],
    }


HFLIP_DIR_PERM = np.array([0, 7, 6, 5, 4, 3, 2, 1], dtype=np.int64)
HFLIP_MOVE_PERM = np.array([0, 7, 6, 5, 4, 3, 2, 1, 8], dtype=np.int64)


def apply_horizontal_flip_actions(actions: np.ndarray) -> np.ndarray:
    """Mirrors egocentric move_dir (index 0) across arena X-axis (exact involution)."""
    out = actions.copy()
    out[..., 0] = HFLIP_MOVE_PERM[out[..., 0]]
    return out


def apply_horizontal_flip_obs_and_actions(
    self_vec: np.ndarray,
    terrain: np.ndarray,
    ally_tokens: np.ndarray,
    enemy_tokens: np.ndarray,
    action_masks: np.ndarray,
    critic_tokens: Optional[np.ndarray] = None,
    critic_mask: Optional[np.ndarray] = None,
    actions: Optional[np.ndarray] = None,
) -> Dict[str, Optional[np.ndarray]]:
    """Pure, exact X-axis mirror (x -> 1 - x, y unchanged) for Obs v13 + egocentric actions.

    Verified algebraically against `crates/tank_core/src/observation.rs` and `tank_ffi/src/lib.rs`.
    Applying this transform twice is an exact involution to floating-point precision.
    """
    sv = self_vec.copy()
    sv[..., 0] = 1.0 - sv[..., 0]
    sv[..., 2] = -sv[..., 2]
    sv[..., 4] = -sv[..., 4]
    sv[..., 6] = -sv[..., 6]

    ter = terrain.reshape(*terrain.shape[:-1], 8, 2)[..., HFLIP_DIR_PERM, :].reshape(terrain.shape).copy()

    a_tok = ally_tokens.copy()
    a_tok[..., 1] = -a_tok[..., 1]
    a_tok[..., 3] = -a_tok[..., 3]

    e_tok = enemy_tokens.copy()
    e_tok[..., 1] = -e_tok[..., 1]
    e_tok[..., 6] = -e_tok[..., 6]

    act_msk = action_masks.copy()
    act_msk[..., 0:9] = act_msk[..., HFLIP_MOVE_PERM]

    c_tok_out: Optional[np.ndarray] = None
    if critic_tokens is not None:
        c_tok_out = critic_tokens.copy()
        if critic_mask is not None:
            valid = critic_mask > 0.5
            c_tok_out[..., 0] = np.where(valid, 1.0 - c_tok_out[..., 0], c_tok_out[..., 0])
            c_tok_out[..., 2] = np.where(valid, -c_tok_out[..., 2], c_tok_out[..., 2])
            c_tok_out[..., 4] = np.where(valid, -c_tok_out[..., 4], c_tok_out[..., 4])
        else:
            c_tok_out[..., 0] = 1.0 - c_tok_out[..., 0]
            c_tok_out[..., 2] = -c_tok_out[..., 2]
            c_tok_out[..., 4] = -c_tok_out[..., 4]

    act_out = apply_horizontal_flip_actions(actions) if actions is not None else None
    return {
        "self_vec": sv,
        "terrain": ter,
        "ally_tokens": a_tok,
        "enemy_tokens": e_tok,
        "action_masks": act_msk,
        "critic_tokens": c_tok_out,
        "actions": act_out,
    }


class RolloutBuffer:
    """Preallocated rollout buffer for mirrored Team-0/Team-1 controlled tanks across E envs."""

    def __init__(
        self,
        steps: int,
        num_envs: int,
        n_agents: int,
        hidden_dim: int,
        max_tanks: int = 40,
    ) -> None:
        self.steps = steps
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.max_tanks = int(max_tanks)
        self.ptr = 0

        self.self_vec = np.zeros((steps, num_envs, n_agents, SELF_DIM), dtype=np.float32)
        self.terrain = np.zeros((steps, num_envs, n_agents, TERRAIN_DIM), dtype=np.float32)
        self.ally_tokens = np.zeros(
            (steps, num_envs, n_agents, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM), dtype=np.float32
        )
        self.ally_mask = np.zeros((steps, num_envs, n_agents, MAX_ALLY_SLOTS), dtype=np.float32)
        self.enemy_tokens = np.zeros(
            (steps, num_envs, n_agents, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM), dtype=np.float32
        )
        self.enemy_mask = np.zeros((steps, num_envs, n_agents, MAX_ENEMY_SLOTS), dtype=np.float32)
        self.global_vec = np.zeros((steps, num_envs, n_agents, GLOBAL_DIM), dtype=np.float32)
        self.action_masks = np.zeros((steps, num_envs, n_agents, ACTION_MASK_DIM), dtype=np.float32)
        self.h_in = np.zeros((steps, num_envs, n_agents, hidden_dim), dtype=np.float32)
        self.alive_mask = np.zeros((steps, num_envs, n_agents), dtype=np.float32)

        self.critic_tokens = np.zeros(
            (steps, num_envs, self.max_tanks, CRITIC_TOKEN_DIM), dtype=np.float32
        )
        self.critic_mask = np.zeros((steps, num_envs, self.max_tanks), dtype=np.float32)
        self.critic_global = np.zeros((steps, num_envs, GLOBAL_DIM), dtype=np.float32)

        self.actions = np.zeros((steps, num_envs, n_agents, 4), dtype=np.int64)
        self.logp = np.zeros((steps, num_envs, n_agents), dtype=np.float32)
        self.rewards = np.zeros((steps, num_envs), dtype=np.float32)
        self.r_win = np.zeros((steps, num_envs), dtype=np.float32)
        self.r_hp = np.zeros((steps, num_envs), dtype=np.float32)
        self.r_ff = np.zeros((steps, num_envs), dtype=np.float32)
        self.values = np.zeros((steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((steps, num_envs), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        self_vec: np.ndarray,
        terrain: np.ndarray,
        ally_tokens: np.ndarray,
        ally_mask: np.ndarray,
        enemy_tokens: np.ndarray,
        enemy_mask: np.ndarray,
        global_vec: np.ndarray,
        action_masks: np.ndarray,
        h_in: np.ndarray,
        critic_tokens: np.ndarray,
        critic_mask: np.ndarray,
        critic_global: np.ndarray,
        actions: np.ndarray,
        logp: np.ndarray,
        r_win: np.ndarray,
        r_hp: np.ndarray,
        r_ff: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        t = self.ptr
        self.self_vec[t] = self_vec
        self.terrain[t] = terrain
        self.ally_tokens[t] = ally_tokens
        self.ally_mask[t] = ally_mask
        self.enemy_tokens[t] = enemy_tokens
        self.enemy_mask[t] = enemy_mask
        self.global_vec[t] = global_vec
        self.action_masks[t] = action_masks
        self.h_in[t] = h_in
        self.alive_mask[t] = self_vec[:, :, 11] * (1.0 - self_vec[:, :, 12])

        n_c = int(critic_tokens.shape[1])
        self.critic_tokens[t].fill(0.0)
        self.critic_mask[t].fill(0.0)
        self.critic_tokens[t, :, :n_c] = critic_tokens[:, : self.max_tanks]
        self.critic_mask[t, :, :n_c] = critic_mask[:, : self.max_tanks]
        self.critic_global[t] = critic_global

        self.actions[t] = actions
        self.logp[t] = logp
        self.r_win[t] = r_win
        self.r_hp[t] = r_hp
        self.r_ff[t] = r_ff
        self.rewards[t] = r_win + r_hp + r_ff
        self.values[t] = values
        self.dones[t] = dones
        self.ptr += 1

    def compute_gae(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> None:
        gae = np.zeros((self.num_envs,), dtype=np.float32)
        for t in reversed(range(self.steps)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_values if t == self.steps - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values


class MAPPOTrainer:
    """CTDE MAPPO optimizer with vectorized recurrent updates, Layer 0 telemetry & v3 levers."""

    def __init__(
        self,
        actor: TankActorNet,
        critic: TankCentralCriticNet,
        cfg: MAPPOConfig,
        device: torch.device,
    ) -> None:
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        if cfg.critic_ortho_init:
            init_critic_orthogonal(self.critic)
        self.cfg = cfg
        self.device = device
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)
        self.ret_norm = RunningMeanStd()
        self.bc_actor: Optional[TankActorNet] = None
        self.update_step = 0
        self.current_actor_lr = float(cfg.actor_lr)
        self.current_critic_lr = float(cfg.critic_lr)
        self.current_ent_coef = float(cfg.entropy_start)
        self._head_max_ent = [math.log(float(d)) for d in HEAD_DIMS]

    def snapshot_bc_actor(self) -> None:
        """Freezes a deep copy of the current (u00000 BC) actor as Baker VPT KL anchor."""
        anchor = copy.deepcopy(self.actor).to(self.device)
        anchor.eval()
        for param in anchor.parameters():
            param.requires_grad_(False)
        self.bc_actor = anchor

    def current_entropy_coef(self, progress_frac: float) -> float:
        p = float(np.clip(progress_frac, 0.0, 1.0))
        return self.cfg.entropy_start + p * (self.cfg.entropy_end - self.cfg.entropy_start)

    def current_kl_bc_coef(self) -> float:
        if self.cfg.kl_bc_start <= 0.0 and self.cfg.kl_bc_end <= 0.0:
            return 0.0
        if self.update_step <= self.cfg.critic_warmup_updates:
            return 0.0
        span = max(1, self.cfg.kl_bc_decay_end_update - self.cfg.critic_warmup_updates)
        p = float(np.clip((self.update_step - self.cfg.critic_warmup_updates - 1) / span, 0.0, 1.0))
        return float(self.cfg.kl_bc_start + p * (self.cfg.kl_bc_end - self.cfg.kl_bc_start))

    def _set_actor_lr(self, lr: float) -> None:
        for pg in self.actor_opt.param_groups:
            pg["lr"] = lr

    def _set_critic_lr(self, lr: float) -> None:
        for pg in self.critic_opt.param_groups:
            pg["lr"] = lr

    def predict_value(
        self,
        critic_tokens: torch.Tensor,
        critic_mask: torch.Tensor,
        critic_global: torch.Tensor,
    ) -> torch.Tensor:
        """Returns value estimate in true return scale (denormalizes when fix_value_norm=True)."""
        raw = self.critic(critic_tokens, critic_mask, critic_global).squeeze(-1)
        if self.cfg.fix_value_norm:
            return self.ret_norm.denormalize(raw)
        return raw

    def update(self, buf: RolloutBuffer, progress_frac: float = 0.0) -> Dict[str, float]:
        self.update_step += 1
        actor_frozen = self.update_step <= self.cfg.critic_warmup_updates
        post_step = max(0, self.update_step - self.cfg.critic_warmup_updates)
        if not actor_frozen:
            if post_step <= self.cfg.post_warmup_updates:
                self._set_actor_lr(self.current_actor_lr * self.cfg.post_warmup_actor_lr_scale)
            else:
                self._set_actor_lr(self.current_actor_lr)
            if self.cfg.auto_pilot:
                self._set_critic_lr(self.current_critic_lr)

        # Layer 0 Telemetry: Explained Variance of critic predictions vs rollout returns
        y_true = buf.returns.reshape(-1)
        y_pred = buf.values.reshape(-1)
        var_y = float(np.var(y_true))
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

        self.ret_norm.update(buf.returns)
        ent_coef = (
            float(np.clip(self.current_ent_coef, self.cfg.auto_ent_min, self.cfg.auto_ent_max))
            if self.cfg.auto_pilot
            else self.current_entropy_coef(progress_frac)
        )
        kl_bc_coef = self.current_kl_bc_coef() if not actor_frozen else 0.0
        use_kl_bc = (not actor_frozen) and (kl_bc_coef > 0.0) and (self.bc_actor is not None)

        # Normalize advantages globally across the full rollout batch (optional A/B)
        if self.cfg.normalize_advantages:
            adv_mean = float(np.mean(buf.advantages))
            adv_std = float(np.std(buf.advantages) + 1e-8)
            norm_adv_np = (buf.advantages - adv_mean) / adv_std
        else:
            norm_adv_np = buf.advantages.astype(np.float32, copy=False)

        env_indices = np.arange(buf.num_envs)
        mb_envs = max(1, buf.num_envs // max(1, self.cfg.num_minibatches))
        total_alive_all = float(max(np.sum(buf.alive_mask), 1.0))

        # Pre-stage full rollout buffer onto target device ONCE across all PPO epochs
        # (eliminates 5x redundant CPU fancy-index copies and PCIe H2D transfers).
        t_len_all = buf.steps
        n_e_all = buf.num_envs
        n_a_all = buf.n_agents
        dev_c_tok = torch.as_tensor(buf.critic_tokens, device=self.device)
        dev_c_msk = torch.as_tensor(buf.critic_mask, device=self.device)
        dev_c_glb = torch.as_tensor(buf.critic_global, device=self.device)
        dev_old_val = torch.as_tensor(buf.values, device=self.device)
        dev_ret = torch.as_tensor(buf.returns, device=self.device)

        dev_bc_logits: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        use_tbptt = (self.cfg.bptt_chunk_len > 0) and (self.cfg.bptt_chunk_len < t_len_all)
        dev_h_in_all: Optional[torch.Tensor] = None
        if not actor_frozen:
            dev_h0 = torch.as_tensor(buf.h_in[0], device=self.device)
            if use_tbptt:
                dev_h_in_all = torch.as_tensor(buf.h_in, device=self.device)
            dev_dones = torch.as_tensor(buf.dones, device=self.device)
            dev_s_v = torch.as_tensor(buf.self_vec, device=self.device)
            dev_ter = torch.as_tensor(buf.terrain, device=self.device)
            dev_a_t = torch.as_tensor(buf.ally_tokens, device=self.device)
            dev_a_m = torch.as_tensor(buf.ally_mask, device=self.device)
            dev_e_t = torch.as_tensor(buf.enemy_tokens, device=self.device)
            dev_e_m = torch.as_tensor(buf.enemy_mask, device=self.device)
            dev_g_v = torch.as_tensor(buf.global_vec, device=self.device)
            dev_am = torch.as_tensor(buf.action_masks, device=self.device)
            dev_act = torch.as_tensor(buf.actions, device=self.device)
            dev_old_logp = torch.as_tensor(buf.logp, device=self.device)
            dev_alive = torch.as_tensor(buf.alive_mask, device=self.device)
            dev_adv = torch.as_tensor(norm_adv_np, device=self.device)

            # Precompute frozen bc_actor logits ONCE before the ppo_epochs loop
            # (eliminates (ppo_epochs - 1) redundant forward passes with bit-exact parity).
            if use_kl_bc and self.bc_actor is not None:
                with torch.inference_mode():
                    b_all = n_e_all * n_a_all
                    bc_h0_all = torch.zeros((b_all, buf.hidden_dim), dtype=dev_h0.dtype, device=self.device)
                    bc_dones_all = dev_dones.unsqueeze(-1).expand(t_len_all, n_e_all, n_a_all).reshape(t_len_all, b_all)
                    bm_all, bs_all, bt_all, bf_all, _ = self.bc_actor.forward_sequence(
                        dev_s_v.reshape(t_len_all, b_all, SELF_DIM),
                        dev_ter.reshape(t_len_all, b_all, TERRAIN_DIM),
                        dev_a_t.reshape(t_len_all, b_all, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM),
                        dev_a_m.reshape(t_len_all, b_all, MAX_ALLY_SLOTS),
                        dev_e_t.reshape(t_len_all, b_all, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM),
                        dev_e_m.reshape(t_len_all, b_all, MAX_ENEMY_SLOTS),
                        dev_g_v.reshape(t_len_all, b_all, GLOBAL_DIM),
                        bc_h0_all,
                        bc_dones_all,
                    )
                    dev_bc_logits = (
                        bm_all.reshape(t_len_all, n_e_all, n_a_all, -1).clone(),
                        bs_all.reshape(t_len_all, n_e_all, n_a_all, -1).clone(),
                        bt_all.reshape(t_len_all, n_e_all, n_a_all, -1).clone(),
                        bf_all.reshape(t_len_all, n_e_all, n_a_all, -1).clone(),
                    )

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        clip_fracs: List[float] = []
        vf_clip_fracs: List[float] = []
        approx_kls: List[float] = []
        head_ent_sums = np.zeros((len(HEAD_DIMS),), dtype=np.float64)
        head_ent_count = 0
        early_stopped = False
        kl_bcs: List[float] = []
        actor_grad_norms: List[float] = []
        critic_grad_norms: List[float] = []

        for _ in range(self.cfg.ppo_epochs):
            epoch_kls: List[float] = []
            np.random.shuffle(env_indices)
            if self.cfg.grad_accum_full_batch:
                self.critic_opt.zero_grad(set_to_none=True)
                if not actor_frozen:
                    self.actor_opt.zero_grad(set_to_none=True)

            for start in range(0, buf.num_envs, mb_envs):
                e_idx = env_indices[start : start + mb_envs]
                if e_idx.size == 0:
                    continue
                t_len = buf.steps
                b_e = e_idx.size
                n_a = buf.n_agents
                b_agents = b_e * n_a
                env_frac = float(b_e) / float(buf.num_envs)
                is_full = (b_e == n_e_all) and (start == 0)
                e_idx_t = None if is_full else torch.as_tensor(e_idx, dtype=torch.long, device=self.device)

                # Critic minibatch [T * B_e, ...] (zero-copy when full-batch, GPU index_select otherwise)
                if is_full:
                    c_tok = dev_c_tok.reshape(t_len * b_e, buf.max_tanks, CRITIC_TOKEN_DIM)
                    c_msk = dev_c_msk.reshape(t_len * b_e, buf.max_tanks)
                    c_glb = dev_c_glb.reshape(t_len * b_e, GLOBAL_DIM)
                    old_val = dev_old_val.reshape(-1)
                    ret_t = dev_ret.reshape(-1)
                else:
                    assert e_idx_t is not None
                    c_tok = dev_c_tok.index_select(1, e_idx_t).reshape(
                        t_len * b_e, buf.max_tanks, CRITIC_TOKEN_DIM
                    )
                    c_msk = dev_c_msk.index_select(1, e_idx_t).reshape(t_len * b_e, buf.max_tanks)
                    c_glb = dev_c_glb.index_select(1, e_idx_t).reshape(t_len * b_e, GLOBAL_DIM)
                    old_val = dev_old_val.index_select(1, e_idx_t).reshape(-1)
                    ret_t = dev_ret.index_select(1, e_idx_t).reshape(-1)

                pred_val = self.critic(c_tok, c_msk, c_glb).squeeze(-1)
                ret_norm_t = self.ret_norm.normalize(ret_t)
                old_val_norm = self.ret_norm.normalize(old_val)
                pred_norm = pred_val if self.cfg.fix_value_norm else self.ret_norm.normalize(pred_val)
                v_loss_unclipped = (pred_norm - ret_norm_t) ** 2

                if self.cfg.value_clip_eps > 0.0:
                    pred_clipped = old_val_norm + torch.clamp(
                        pred_norm - old_val_norm,
                        -self.cfg.value_clip_eps,
                        self.cfg.value_clip_eps,
                    )
                    v_loss_clipped = (pred_clipped - ret_norm_t) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    with torch.no_grad():
                        vf_cf = float(
                            ((pred_norm - old_val_norm).abs() > self.cfg.value_clip_eps)
                            .float()
                            .mean()
                            .item()
                        )
                else:
                    v_loss = 0.5 * v_loss_unclipped.mean()
                    vf_cf = 0.0

                if self.cfg.grad_accum_full_batch:
                    (env_frac * self.cfg.value_loss_coef * v_loss).backward()
                else:
                    self.critic_opt.zero_grad(set_to_none=True)
                    (self.cfg.value_loss_coef * v_loss).backward()
                    c_gn = float(
                        nn.utils.clip_grad_norm_(
                            self.critic.parameters(), self.cfg.max_grad_norm
                        ).item()
                    )
                    self.critic_opt.step()
                    critic_grad_norms.append(c_gn)

                value_losses.append(float(v_loss.item()))
                vf_clip_fracs.append(vf_cf)

                if actor_frozen:
                    continue

                # Vectorized Actor minibatch from pre-staged GPU tensors (zero PCIe copy)
                if is_full:
                    h0 = dev_h0.reshape(b_agents, buf.hidden_dim)
                    dones_t = dev_dones.unsqueeze(-1).expand(t_len, b_e, n_a).reshape(t_len, b_agents)
                    s_v = dev_s_v.reshape(t_len, b_agents, SELF_DIM)
                    ter = dev_ter.reshape(t_len, b_agents, TERRAIN_DIM)
                    a_t = dev_a_t.reshape(t_len, b_agents, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM)
                    a_m = dev_a_m.reshape(t_len, b_agents, MAX_ALLY_SLOTS)
                    e_t = dev_e_t.reshape(t_len, b_agents, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM)
                    e_m = dev_e_m.reshape(t_len, b_agents, MAX_ENEMY_SLOTS)
                    g_v = dev_g_v.reshape(t_len, b_agents, GLOBAL_DIM)
                    am = dev_am.reshape(t_len * b_agents, ACTION_MASK_DIM)
                    act_t = dev_act.reshape(t_len * b_agents, 4)
                    old_logp = dev_old_logp
                    alive = dev_alive
                    adv = dev_adv.unsqueeze(-1)
                else:
                    assert e_idx_t is not None
                    h0 = dev_h0.index_select(0, e_idx_t).reshape(b_agents, buf.hidden_dim)
                    dones_t = (
                        dev_dones.index_select(1, e_idx_t)
                        .unsqueeze(-1)
                        .expand(t_len, b_e, n_a)
                        .reshape(t_len, b_agents)
                    )
                    s_v = dev_s_v.index_select(1, e_idx_t).reshape(t_len, b_agents, SELF_DIM)
                    ter = dev_ter.index_select(1, e_idx_t).reshape(t_len, b_agents, TERRAIN_DIM)
                    a_t = dev_a_t.index_select(1, e_idx_t).reshape(
                        t_len, b_agents, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM
                    )
                    a_m = dev_a_m.index_select(1, e_idx_t).reshape(t_len, b_agents, MAX_ALLY_SLOTS)
                    e_t = dev_e_t.index_select(1, e_idx_t).reshape(
                        t_len, b_agents, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM
                    )
                    e_m = dev_e_m.index_select(1, e_idx_t).reshape(t_len, b_agents, MAX_ENEMY_SLOTS)
                    g_v = dev_g_v.index_select(1, e_idx_t).reshape(t_len, b_agents, GLOBAL_DIM)
                    am = dev_am.index_select(1, e_idx_t).reshape(t_len * b_agents, ACTION_MASK_DIM)
                    act_t = dev_act.index_select(1, e_idx_t).reshape(t_len * b_agents, 4)
                    old_logp = dev_old_logp.index_select(1, e_idx_t)
                    alive = dev_alive.index_select(1, e_idx_t)
                    adv = dev_adv.index_select(1, e_idx_t).unsqueeze(-1)

                if use_tbptt and dev_h_in_all is not None:
                    chunk_len = int(self.cfg.bptt_chunk_len)
                    if t_len % chunk_len == 0:
                        n_chunks = t_len // chunk_len
                        c_starts = torch.arange(0, t_len, chunk_len, device=self.device)
                        if is_full:
                            h0_c = dev_h_in_all.index_select(0, c_starts).reshape(
                                n_chunks * b_agents, buf.hidden_dim
                            )
                        else:
                            assert e_idx_t is not None
                            h0_c = (
                                dev_h_in_all.index_select(0, c_starts)
                                .index_select(1, e_idx_t)
                                .reshape(n_chunks * b_agents, buf.hidden_dim)
                            )
                        nb = n_chunks * b_agents
                        def _chunkify(x: torch.Tensor) -> torch.Tensor:
                            return (
                                x.reshape(n_chunks, chunk_len, b_agents, *x.shape[2:])
                                .transpose(0, 1)
                                .reshape(chunk_len, nb, *x.shape[2:])
                            )
                        cm, cs, ct, cf_l, _ = self.actor.forward_sequence(
                            _chunkify(s_v),
                            _chunkify(ter),
                            _chunkify(a_t),
                            _chunkify(a_m),
                            _chunkify(e_t),
                            _chunkify(e_m),
                            _chunkify(g_v),
                            h0_c,
                            _chunkify(dones_t),
                        )
                        def _unchunkify(x: torch.Tensor) -> torch.Tensor:
                            return (
                                x.reshape(chunk_len, n_chunks, b_agents, -1)
                                .transpose(0, 1)
                                .reshape(t_len, b_agents, -1)
                            )
                        m_lg = _unchunkify(cm)
                        s_lg = _unchunkify(cs)
                        t_lg = _unchunkify(ct)
                        f_lg = _unchunkify(cf_l)
                    else:
                        h_mb = (
                            dev_h_in_all.reshape(t_len, b_agents, buf.hidden_dim)
                            if is_full
                            else dev_h_in_all.index_select(1, e_idx_t).reshape(
                                t_len, b_agents, buf.hidden_dim
                            )
                        )
                        ms, ss, ts, fs = [], [], [], []
                        for t0 in range(0, t_len, chunk_len):
                            t1 = min(t0 + chunk_len, t_len)
                            cm, cs, ct, cf_l, _ = self.actor.forward_sequence(
                                s_v[t0:t1],
                                ter[t0:t1],
                                a_t[t0:t1],
                                a_m[t0:t1],
                                e_t[t0:t1],
                                e_m[t0:t1],
                                g_v[t0:t1],
                                h_mb[t0],
                                dones_t[t0:t1],
                            )
                            ms.append(cm)
                            ss.append(cs)
                            ts.append(ct)
                            fs.append(cf_l)
                        m_lg = torch.cat(ms, dim=0)
                        s_lg = torch.cat(ss, dim=0)
                        t_lg = torch.cat(ts, dim=0)
                        f_lg = torch.cat(fs, dim=0)
                else:
                    m_lg, s_lg, t_lg, f_lg, _ = self.actor.forward_sequence(
                        s_v, ter, a_t, a_m, e_t, e_m, g_v, h0, dones_t
                    )
                flat_logits = (
                    m_lg.reshape(t_len * b_agents, -1),
                    s_lg.reshape(t_len * b_agents, -1),
                    t_lg.reshape(t_len * b_agents, -1),
                    f_lg.reshape(t_len * b_agents, -1),
                )
                dists = multi_head_distributions(flat_logits, am)
                new_logp = sum(d.log_prob(act_t[:, hi]) for hi, d in enumerate(dists)).reshape(
                    t_len, b_e, n_a
                )
                new_ent = sum(d.entropy() for d in dists).reshape(t_len, b_e, n_a)

                log_ratio = torch.clamp(new_logp - old_logp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv

                mb_alive_sum = alive.sum().clamp(min=1.0)
                denom = (
                    torch.tensor(total_alive_all, dtype=alive.dtype, device=self.device)
                    if self.cfg.grad_accum_full_batch
                    else mb_alive_sum
                )
                pg_loss = -(torch.min(surr1, surr2) * alive).sum() / denom
                ent_loss = (new_ent * alive).sum() / denom
                actor_loss = pg_loss - ent_coef * ent_loss

                kl_bc_val = 0.0
                if dev_bc_logits is not None:
                    if is_full:
                        bc_flat = tuple(x.reshape(t_len * b_agents, -1) for x in dev_bc_logits)
                    else:
                        assert e_idx_t is not None
                        bc_flat = tuple(
                            x.index_select(1, e_idx_t).reshape(t_len * b_agents, -1)
                            for x in dev_bc_logits
                        )
                    kl_elem = strict_masked_kl_divergence(flat_logits, bc_flat, am).reshape(
                        t_len, b_e, n_a
                    )
                    kl_bc_loss = (kl_elem * alive).sum() / denom
                    actor_loss = actor_loss + kl_bc_coef * kl_bc_loss
                    kl_bc_val = float(((kl_elem * alive).sum() / mb_alive_sum).item())

                if self.cfg.grad_accum_full_batch:
                    actor_loss.backward()
                else:
                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    a_gn = float(
                        nn.utils.clip_grad_norm_(
                            self.actor.parameters(), self.cfg.max_grad_norm
                        ).item()
                    )
                    self.actor_opt.step()
                    actor_grad_norms.append(a_gn)

                with torch.no_grad():
                    pg_report = float((-(torch.min(surr1, surr2) * alive).sum() / mb_alive_sum).item())
                    ent_report = float(((new_ent * alive).sum() / mb_alive_sum).item())
                    cf = (((ratio - 1.0).abs() > self.cfg.clip_eps).float() * alive).sum() / mb_alive_sum
                    # Exact positive Schulman KL estimator: (r - 1) - log(r) >= 0
                    akl = (((ratio - 1.0) - log_ratio) * alive).sum() / mb_alive_sum
                    if self.cfg.auto_pilot:
                        for hi, d in enumerate(dists):
                            h_ent_t = d.entropy().reshape(t_len, b_e, n_a)
                            head_ent_sums[hi] += float(((h_ent_t * alive).sum() / mb_alive_sum).item())
                        head_ent_count += 1
                policy_losses.append(pg_report)
                entropies.append(ent_report)
                clip_fracs.append(float(cf.item()))
                akl_val = float(max(0.0, akl.item()))
                approx_kls.append(akl_val)
                epoch_kls.append(akl_val)
                kl_bcs.append(kl_bc_val)

            if self.cfg.grad_accum_full_batch:
                c_gn = float(
                    nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.cfg.max_grad_norm
                    ).item()
                )
                self.critic_opt.step()
                critic_grad_norms.append(c_gn)
                if not actor_frozen:
                    a_gn = float(
                        nn.utils.clip_grad_norm_(
                            self.actor.parameters(), self.cfg.max_grad_norm
                        ).item()
                    )
                    self.actor_opt.step()
                    actor_grad_norms.append(a_gn)

            # Auto-Pilot Pillar 2: PPO epoch early stopping on per-head KL spike
            if self.cfg.auto_pilot and (not actor_frozen) and epoch_kls:
                ep_kl_ph = float(np.mean(epoch_kls)) / float(len(HEAD_DIMS))
                if ep_kl_ph > self.cfg.kl_early_stop_mult * self.cfg.target_kl_per_head:
                    early_stopped = True
                    break

        mean_kl = float(np.mean(approx_kls)) if approx_kls else 0.0
        kl_per_head = mean_kl / float(len(HEAD_DIMS))
        mean_ent = float(np.mean(entropies)) if entropies else 0.0
        ent_min_ratio = 0.0
        ent_max_ratio = 0.0
        if self.cfg.auto_pilot and (not actor_frozen):
            # Auto-Pilot Pillar 1: Per-head normalized KL-adaptive LR (per-update, post-warmup)
            if post_step > self.cfg.post_warmup_updates and mean_kl > 0.0:
                if kl_per_head > 2.0 * self.cfg.target_kl_per_head:
                    self.current_actor_lr = max(
                        self.cfg.auto_lr_min, self.current_actor_lr / self.cfg.auto_lr_factor
                    )
                elif kl_per_head < 0.5 * self.cfg.target_kl_per_head:
                    self.current_actor_lr = min(
                        self.cfg.auto_lr_max, self.current_actor_lr * self.cfg.auto_lr_factor
                    )
                self.current_critic_lr = float(
                    np.clip(self.current_actor_lr * self.cfg.auto_critic_lr_ratio, 1e-4, 1e-3)
                )
                self._set_actor_lr(self.current_actor_lr)
                self._set_critic_lr(self.current_critic_lr)
            # Auto-Pilot Pillar 3: 2-sided per-head entropy band guard (ceiling priority)
            if head_ent_count > 0:
                ratios = [
                    float((head_ent_sums[hi] / head_ent_count) / max(self._head_max_ent[hi], 1e-6))
                    for hi in range(len(HEAD_DIMS))
                ]
                ent_min_ratio = float(min(ratios))
                ent_max_ratio = float(max(ratios))
                if ent_max_ratio > self.cfg.auto_ent_ceil_ratio or mean_ent > self.cfg.auto_ent_total_ceil:
                    self.current_ent_coef = max(self.cfg.auto_ent_min, self.current_ent_coef * 0.75)
                elif ent_min_ratio < self.cfg.auto_ent_floor_ratio:
                    self.current_ent_coef = min(self.cfg.auto_ent_max, self.current_ent_coef * 1.25)

        return {
            "update_step": float(self.update_step),
            "actor_frozen": 1.0 if actor_frozen else 0.0,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "entropy_coef": ent_coef,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "vf_clip_frac": float(np.mean(vf_clip_fracs)) if vf_clip_fracs else 0.0,
            "explained_variance": explained_var,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "actor_grad_norm": float(np.mean(actor_grad_norms)) if actor_grad_norms else 0.0,
            "critic_grad_norm": float(np.mean(critic_grad_norms)) if critic_grad_norms else 0.0,
            "kl_bc": float(np.mean(kl_bcs)) if kl_bcs else 0.0,
            "kl_bc_coef": kl_bc_coef,
            "r_win_mean": float(np.mean(buf.r_win)),
            "r_hp_mean": float(np.mean(buf.r_hp)),
            "r_ff_mean": float(np.mean(buf.r_ff)),
            "r_total_mean": float(np.mean(buf.rewards)),
            "actor_lr": float(self.actor_opt.param_groups[0]["lr"]),
            "critic_lr": float(self.critic_opt.param_groups[0]["lr"]),
            "kl_per_head": kl_per_head,
            "ent_min_ratio": ent_min_ratio,
            "ent_max_ratio": ent_max_ratio,
            "early_stopped": 1.0 if early_stopped else 0.0,
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "bc_actor": self.bc_actor.state_dict() if self.bc_actor is not None else None,
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "ret_norm": self.ret_norm.state_dict(),
            "update_step": self.update_step,
            "auto_pilot_state": {
                "current_actor_lr": float(self.current_actor_lr),
                "current_critic_lr": float(self.current_critic_lr),
                "current_ent_coef": float(self.current_ent_coef),
            },
            "cfg": self.cfg.to_dict(),
        }

    def load_state_dict(self, ckpt: Dict[str, object]) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if ckpt.get("bc_actor") is not None:
            self.snapshot_bc_actor()
            assert self.bc_actor is not None
            self.bc_actor.load_state_dict(ckpt["bc_actor"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.ret_norm.load_state_dict(ckpt["ret_norm"])
        self.update_step = int(ckpt["update_step"])
        ap = ckpt.get("auto_pilot_state")
        if isinstance(ap, dict):
            self.current_actor_lr = float(ap.get("current_actor_lr", self.cfg.actor_lr))
            self.current_critic_lr = float(ap.get("current_critic_lr", self.cfg.critic_lr))
            self.current_ent_coef = float(ap.get("current_ent_coef", self.cfg.entropy_start))
            self._set_actor_lr(self.current_actor_lr)
            self._set_critic_lr(self.current_critic_lr)
