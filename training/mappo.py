"""TankVex M4 CTDE MAPPO Trainer (Locked Contract v2).

Implements:
- Shared fog-safe GRU Actor (`TankActorNet`) + Training-only Centralized Critic (`TankCentralCriticNet`)
- Optional short BC warm-start (`bc_train_on_buffer`) as weight initialization only (BC loss = 0 during MAPPO)
- Vectorized `[T*B]` pre-encoding before GRUCell loop for fast CUDA throughput
- GAE (lambda=0.95, gamma=0.997 per 5 Hz decision step, rollout_steps=256 for long-horizon credit)
- PPO clip (0.2), epochs (5-10, default 6), minibatch by envs (preserves GRU sequence continuity)
- Linear entropy decay (0.01 -> 0.003), value clipping + running return normalization, grad clip (0.5)
- Curriculum transition Critic Warmup (actor frozen, default 15 updates) + temporary actor LR scaling
- Strict 4-head action masking and dead-tank gradient masking
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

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

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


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
) -> Dict[str, float]:
    """Supervised Behavioral Cloning warm-start (weight initialization only; BC loss = 0 during MAPPO).

    Trains `actor` via truncated-BPTT `forward_sequence` with strict 4-head action masking and
    alive-only cross-entropy so dead tanks never corrupt gradients.
    """
    t_total, num_envs, n_agents = actions_buf.shape[:3]
    if t_total <= 0 or epochs <= 0:
        return {
            "bc_loss_init": 0.0,
            "bc_loss_final": 0.0,
            "bc_acc_move": 0.0,
            "bc_acc_target": 0.0,
            "bc_acc_fire": 0.0,
        }

    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    env_indices = np.arange(num_envs)
    mb_envs = max(1, num_envs // max(1, num_minibatches))
    c_len = max(1, min(chunk_len, t_total))

    loss_init = 0.0
    loss_final = 0.0
    acc_move = 0.0
    acc_target = 0.0
    acc_fire = 0.0

    for ep in range(epochs):
        np.random.shuffle(env_indices)
        ep_losses: List[float] = []
        ep_m_ok = 0.0
        ep_t_ok = 0.0
        ep_f_ok = 0.0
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
                masked = TankActorNet.apply_action_masks(flat_logits, am[alive_idx])
                targets = act_t[alive_idx]

                loss = (
                    F.cross_entropy(masked[0], targets[:, 0])
                    + F.cross_entropy(masked[1], targets[:, 1])
                    + F.cross_entropy(masked[2], targets[:, 2])
                    + F.cross_entropy(masked[3], targets[:, 3])
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                opt.step()

                ep_losses.append(float(loss.item()))
                with torch.no_grad():
                    n_ok = float(targets.shape[0])
                    ep_alive += n_ok
                    ep_m_ok += float((masked[0].argmax(dim=-1) == targets[:, 0]).sum().item())
                    ep_t_ok += float((masked[2].argmax(dim=-1) == targets[:, 2]).sum().item())
                    ep_f_ok += float((masked[3].argmax(dim=-1) == targets[:, 3]).sum().item())

        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if ep == 0:
            loss_init = mean_loss
        loss_final = mean_loss
        if ep_alive > 0.0:
            acc_move = ep_m_ok / ep_alive
            acc_target = ep_t_ok / ep_alive
            acc_fire = ep_f_ok / ep_alive

    return {
        "bc_loss_init": loss_init,
        "bc_loss_final": loss_final,
        "bc_acc_move": acc_move,
        "bc_acc_target": acc_target,
        "bc_acc_fire": acc_fire,
    }


class RolloutBuffer:
    """Preallocated rollout buffer for mirrored Team-0/Team-1 controlled tanks across E envs."""

    def __init__(self, steps: int, num_envs: int, n_agents: int, hidden_dim: int) -> None:
        self.steps = steps
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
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

        self.critic_tokens = np.zeros((steps, num_envs, 20, CRITIC_TOKEN_DIM), dtype=np.float32)
        self.critic_mask = np.zeros((steps, num_envs, 20), dtype=np.float32)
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
        self.alive_mask[t] = self_vec[:, :, 11]

        self.critic_tokens[t] = critic_tokens
        self.critic_mask[t] = critic_mask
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
    """CTDE MAPPO optimizer with vectorized recurrent updates and critic warmup."""

    def __init__(
        self,
        actor: TankActorNet,
        critic: TankCentralCriticNet,
        cfg: MAPPOConfig,
        device: torch.device,
    ) -> None:
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.cfg = cfg
        self.device = device
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)
        self.ret_norm = RunningMeanStd()
        self.update_step = 0

    def current_entropy_coef(self, progress_frac: float) -> float:
        p = float(np.clip(progress_frac, 0.0, 1.0))
        return self.cfg.entropy_start + p * (self.cfg.entropy_end - self.cfg.entropy_start)

    def _set_actor_lr(self, lr: float) -> None:
        for pg in self.actor_opt.param_groups:
            pg["lr"] = lr

    def update(self, buf: RolloutBuffer, progress_frac: float = 0.0) -> Dict[str, float]:
        self.update_step += 1
        actor_frozen = self.update_step <= self.cfg.critic_warmup_updates
        if not actor_frozen:
            post_step = self.update_step - self.cfg.critic_warmup_updates
            if post_step <= self.cfg.post_warmup_updates:
                self._set_actor_lr(self.cfg.actor_lr * self.cfg.post_warmup_actor_lr_scale)
            else:
                self._set_actor_lr(self.cfg.actor_lr)

        self.ret_norm.update(buf.returns)
        ent_coef = self.current_entropy_coef(progress_frac)

        # Normalize advantages globally across the rollout batch
        adv_mean = float(np.mean(buf.advantages))
        adv_std = float(np.std(buf.advantages) + 1e-8)
        norm_adv_np = (buf.advantages - adv_mean) / adv_std

        env_indices = np.arange(buf.num_envs)
        mb_envs = max(1, buf.num_envs // max(1, self.cfg.num_minibatches))

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        clip_fracs: List[float] = []

        for _ in range(self.cfg.ppo_epochs):
            np.random.shuffle(env_indices)
            for start in range(0, buf.num_envs, mb_envs):
                e_idx = env_indices[start : start + mb_envs]
                if e_idx.size == 0:
                    continue
                t_len = buf.steps
                b_e = e_idx.size
                n_a = buf.n_agents
                b_agents = b_e * n_a

                # Critic minibatch [T * B_e, ...]
                c_tok = torch.as_tensor(buf.critic_tokens[:, e_idx], device=self.device).reshape(
                    t_len * b_e, 20, CRITIC_TOKEN_DIM
                )
                c_msk = torch.as_tensor(buf.critic_mask[:, e_idx], device=self.device).reshape(
                    t_len * b_e, 20
                )
                c_glb = torch.as_tensor(buf.critic_global[:, e_idx], device=self.device).reshape(
                    t_len * b_e, GLOBAL_DIM
                )
                old_val = torch.as_tensor(buf.values[:, e_idx], device=self.device).reshape(-1)
                ret_t = torch.as_tensor(buf.returns[:, e_idx], device=self.device).reshape(-1)

                pred_val = self.critic(c_tok, c_msk, c_glb).squeeze(-1)
                ret_norm_t = self.ret_norm.normalize(ret_t)
                old_val_norm = self.ret_norm.normalize(old_val)
                pred_norm = self.ret_norm.normalize(pred_val)
                pred_clipped = old_val_norm + torch.clamp(
                    pred_norm - old_val_norm,
                    -self.cfg.value_clip_eps,
                    self.cfg.value_clip_eps,
                )
                v_loss_unclipped = (pred_norm - ret_norm_t) ** 2
                v_loss_clipped = (pred_clipped - ret_norm_t) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                self.critic_opt.zero_grad(set_to_none=True)
                (self.cfg.value_loss_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                self.critic_opt.step()
                value_losses.append(float(v_loss.item()))

                if actor_frozen:
                    continue

                # Vectorized Actor minibatch: single bulk host->GPU transfer + [T*B] pre-encode
                h0 = torch.as_tensor(buf.h_in[0, e_idx], device=self.device).reshape(
                    b_agents, buf.hidden_dim
                )
                dones_t = (
                    torch.as_tensor(buf.dones[:, e_idx], device=self.device)
                    .unsqueeze(-1)
                    .expand(t_len, b_e, n_a)
                    .reshape(t_len, b_agents)
                )
                s_v = torch.as_tensor(buf.self_vec[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, SELF_DIM
                )
                ter = torch.as_tensor(buf.terrain[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, TERRAIN_DIM
                )
                a_t = torch.as_tensor(buf.ally_tokens[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM
                )
                a_m = torch.as_tensor(buf.ally_mask[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, MAX_ALLY_SLOTS
                )
                e_t = torch.as_tensor(buf.enemy_tokens[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM
                )
                e_m = torch.as_tensor(buf.enemy_mask[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, MAX_ENEMY_SLOTS
                )
                g_v = torch.as_tensor(buf.global_vec[:, e_idx], device=self.device).reshape(
                    t_len, b_agents, GLOBAL_DIM
                )
                am = torch.as_tensor(buf.action_masks[:, e_idx], device=self.device).reshape(
                    t_len * b_agents, ACTION_MASK_DIM
                )
                act_t = torch.as_tensor(buf.actions[:, e_idx], device=self.device).reshape(
                    t_len * b_agents, 4
                )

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

                old_logp = torch.as_tensor(buf.logp[:, e_idx], device=self.device)
                alive = torch.as_tensor(buf.alive_mask[:, e_idx], device=self.device)
                adv = torch.as_tensor(norm_adv_np[:, e_idx], device=self.device).unsqueeze(-1)

                log_ratio = torch.clamp(new_logp - old_logp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv

                denom = alive.sum().clamp(min=1.0)
                pg_loss = -(torch.min(surr1, surr2) * alive).sum() / denom
                ent_loss = (new_ent * alive).sum() / denom
                actor_loss = pg_loss - ent_coef * ent_loss

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
                self.actor_opt.step()

                policy_losses.append(float(pg_loss.item()))
                entropies.append(float(ent_loss.item()))
                with torch.no_grad():
                    cf = (((ratio - 1.0).abs() > self.cfg.clip_eps).float() * alive).sum() / denom
                    clip_fracs.append(float(cf.item()))

        return {
            "update_step": float(self.update_step),
            "actor_frozen": 1.0 if actor_frozen else 0.0,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "entropy_coef": ent_coef,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "r_win_mean": float(np.mean(buf.r_win)),
            "r_hp_mean": float(np.mean(buf.r_hp)),
            "r_ff_mean": float(np.mean(buf.r_ff)),
            "r_total_mean": float(np.mean(buf.rewards)),
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "ret_norm": self.ret_norm.state_dict(),
            "update_step": self.update_step,
            "cfg": self.cfg.to_dict(),
        }

    def load_state_dict(self, ckpt: Dict[str, object]) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.ret_norm.load_state_dict(ckpt["ret_norm"])
        self.update_step = int(ckpt["update_step"])
