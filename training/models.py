"""TankVex M3 CTDE PyTorch Models: Fog-Safe Set-Based GRU Actor & Centralized Critic.

Architecture Contract (Blueprint v1.1 + M3 Lock):
- Actor (exported to ONNX for Android 5 Hz batch-20 inference):
    * Strictly local fog-safe inputs: self(24), terrain(16), ally(9x15) + mask,
      enemy(10x17) + mask, global(7), recurrent h_in(H).
    * Explicit class embedding from self[:, 19:23] (4 tank classes).
    * Masked set-pooling over variable ally/enemy counts + explicit death mask.
    * 4 multi-discrete heads: move_dir(9), speed_level(3), target_slot(12), fire_cmd(2).
- Centralized Critic (training-only, NEVER exported to Android):
    * Dynamic 1..20 tanks via permutation-invariant masked mean+max entity pooling.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

SELF_DIM = 24
TERRAIN_DIM = 16
MAX_ALLY_SLOTS = 9
ALLY_TOKEN_DIM = 15
MAX_ENEMY_SLOTS = 10
ENEMY_TOKEN_DIM = 17
GLOBAL_DIM = 7
CRITIC_TOKEN_DIM = 20

HEAD_DIMS = (9, 3, 12, 2)  # move_dir, speed_level, target_slot, fire_cmd
ACTION_MASK_DIM = sum(HEAD_DIMS)  # 26


def masked_mean_max_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant masked mean + max pooling over entity set [B, N, D]."""
    m = mask.to(dtype=tokens.dtype).unsqueeze(-1)  # [B, N, 1]
    masked = tokens * m
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_pool = masked.sum(dim=1) / denom

    neg_large = torch.tensor(-1e4, dtype=tokens.dtype, device=tokens.device)
    max_in = torch.where(m > 0.5, tokens, neg_large)
    has_any = (m.sum(dim=1) > 0.5).to(dtype=tokens.dtype)
    max_pool = max_in.max(dim=1).values * has_any
    return torch.cat([mean_pool, max_pool], dim=-1)


class TankActorNet(nn.Module):
    """Fog-safe Set-Based Entity Encoder + GRUCell Actor for 5 Hz batch-20 inference."""

    def __init__(
        self,
        entity_dim: int = 48,
        hidden_dim: int = 128,
        class_embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.class_proj = nn.Linear(4, class_embed_dim, bias=False)
        self.self_enc = nn.Sequential(
            nn.Linear(SELF_DIM + TERRAIN_DIM + GLOBAL_DIM + class_embed_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.ally_enc = nn.Sequential(
            nn.Linear(ALLY_TOKEN_DIM, entity_dim),
            nn.GELU(),
            nn.Linear(entity_dim, entity_dim),
            nn.GELU(),
        )
        self.enemy_enc = nn.Sequential(
            nn.Linear(ENEMY_TOKEN_DIM, entity_dim),
            nn.GELU(),
            nn.Linear(entity_dim, entity_dim),
            nn.GELU(),
        )

        # Fuse self/terrain/global (96) + ally mean+max (2*entity_dim) + enemy mean+max (2*entity_dim)
        # + normalized counts (ally_count/9, enemy_count/10)
        fused_dim = 96 + 4 * entity_dim + 2
        self.fuse = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        self.head_move = nn.Linear(hidden_dim, HEAD_DIMS[0])
        self.head_speed = nn.Linear(hidden_dim, HEAD_DIMS[1])
        # Permutation-equivariant pointer head for enemy slots 0..9 + special slots 10..11
        self.target_query = nn.Linear(hidden_dim, entity_dim)
        self.target_key = nn.Linear(entity_dim, entity_dim)
        self.target_scale = float(entity_dim) ** -0.5
        self.head_target_special = nn.Linear(hidden_dim, 2)
        self.head_fire = nn.Linear(hidden_dim, HEAD_DIMS[3])

    def _compute_target_logits(
        self, h_out: torch.Tensor, enemy_emb: torch.Tensor
    ) -> torch.Tensor:
        """Scores enemy slots 0..9 via scaled dot-product pointer + special slots 10..11."""
        q = self.target_query(h_out).unsqueeze(1)  # [N, 1, D]
        k = self.target_key(enemy_emb)  # [N, MAX_ENEMY_SLOTS, D]
        slot_logits = (q * k).sum(dim=-1) * self.target_scale  # [N, 10]
        special_logits = self.head_target_special(h_out)  # [N, 2]
        return torch.cat([slot_logits, special_logits], dim=-1)  # [N, 12]

    def encode_obs(
        self,
        self_vec: torch.Tensor,
        terrain: torch.Tensor,
        ally_tokens: torch.Tensor,
        ally_mask: torch.Tensor,
        enemy_tokens: torch.Tensor,
        enemy_mask: torch.Tensor,
        global_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encodes [N, ...] local fog-safe observations into (fused GRU input, alive_mask, enemy_emb)."""
        # Class one-hot is at self_vec[:, 19:23]; alive=11, disabled=12
        cls_emb = self.class_proj(self_vec[:, 19:23])
        alive_mask = self_vec[:, 11:12] * (1.0 - self_vec[:, 12:13])

        s_feat = self.self_enc(torch.cat([self_vec, terrain, global_vec, cls_emb], dim=-1))
        a_feat = masked_mean_max_pool(self.ally_enc(ally_tokens), ally_mask)
        enemy_emb = self.enemy_enc(enemy_tokens)
        e_feat = masked_mean_max_pool(enemy_emb, enemy_mask)

        ally_count = ally_mask.to(dtype=s_feat.dtype).sum(dim=1, keepdim=True) / float(
            MAX_ALLY_SLOTS
        )
        enemy_count = enemy_mask.to(dtype=s_feat.dtype).sum(dim=1, keepdim=True) / float(
            MAX_ENEMY_SLOTS
        )

        x = self.fuse(torch.cat([s_feat, a_feat, e_feat, ally_count, enemy_count], dim=-1))
        return x, alive_mask, enemy_emb

    def forward(
        self,
        self_vec: torch.Tensor,
        terrain: torch.Tensor,
        ally_tokens: torch.Tensor,
        ally_mask: torch.Tensor,
        enemy_tokens: torch.Tensor,
        enemy_mask: torch.Tensor,
        global_vec: torch.Tensor,
        h_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, alive_mask, enemy_emb = self.encode_obs(
            self_vec, terrain, ally_tokens, ally_mask, enemy_tokens, enemy_mask, global_vec
        )
        h_next = self.gru(x, h_in)
        # Death mask: zero recurrent state for eliminated tanks so dead slots carry zero noise
        h_out = h_next * alive_mask

        move_logits = self.head_move(h_out)
        speed_logits = self.head_speed(h_out)
        target_logits = self._compute_target_logits(h_out, enemy_emb)
        fire_logits = self.head_fire(h_out)
        return move_logits, speed_logits, target_logits, fire_logits, h_out

    def forward_sequence(
        self,
        self_vec: torch.Tensor,
        terrain: torch.Tensor,
        ally_tokens: torch.Tensor,
        ally_mask: torch.Tensor,
        enemy_tokens: torch.Tensor,
        enemy_mask: torch.Tensor,
        global_vec: torch.Tensor,
        h0: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized [T, B, ...] sequence forward: pre-encodes [T*B] once before GRUCell loop.

        Numerically equivalent to calling `forward(...)` step-by-step with done resets, while
        avoiding T separate CUDA launches for entity encoders and output heads.
        """
        t_len, batch_size = self_vec.shape[0], self_vec.shape[1]
        tb = t_len * batch_size

        x_flat, alive_flat, enemy_emb_flat = self.encode_obs(
            self_vec.reshape(tb, SELF_DIM),
            terrain.reshape(tb, TERRAIN_DIM),
            ally_tokens.reshape(tb, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM),
            ally_mask.reshape(tb, MAX_ALLY_SLOTS),
            enemy_tokens.reshape(tb, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM),
            enemy_mask.reshape(tb, MAX_ENEMY_SLOTS),
            global_vec.reshape(tb, GLOBAL_DIM),
        )
        x_seq = x_flat.reshape(t_len, batch_size, self.hidden_dim)
        alive_seq = alive_flat.reshape(t_len, batch_size, 1)

        h = h0
        h_steps = []
        for t in range(t_len):
            if t > 0:
                keep = (1.0 - dones[t - 1]).unsqueeze(-1)
                h = h * keep
            h = self.gru(x_seq[t], h) * alive_seq[t]
            h_steps.append(h)

        h_seq = torch.stack(h_steps, dim=0)  # [T, B, H]
        h_flat = h_seq.reshape(tb, self.hidden_dim)

        move_logits = self.head_move(h_flat).reshape(t_len, batch_size, HEAD_DIMS[0])
        speed_logits = self.head_speed(h_flat).reshape(t_len, batch_size, HEAD_DIMS[1])
        target_logits = self._compute_target_logits(h_flat, enemy_emb_flat).reshape(
            t_len, batch_size, HEAD_DIMS[2]
        )
        fire_logits = self.head_fire(h_flat).reshape(t_len, batch_size, HEAD_DIMS[3])
        return move_logits, speed_logits, target_logits, fire_logits, h

    @staticmethod
    def apply_action_masks(
        logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        action_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Masks illegal discrete choices using -1e9 additive mask from Rust action_masks."""
        neg_inf = torch.tensor(-1e9, dtype=logits[0].dtype, device=logits[0].device)
        splits = torch.split(action_masks, HEAD_DIMS, dim=-1)
        out = []
        for lg, mk in zip(logits, splits):
            out.append(torch.where(mk > 0.5, lg, neg_inf))
        return out[0], out[1], out[2], out[3]


class TankCentralCriticNet(nn.Module):
    """Training-only Set-Based Centralized Critic supporting dynamic 1..20 tanks."""

    def __init__(self, entity_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.entity_enc = nn.Sequential(
            nn.Linear(CRITIC_TOKEN_DIM, entity_dim),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            nn.Linear(entity_dim, entity_dim),
            nn.GELU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * entity_dim + GLOBAL_DIM + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        critic_tokens: torch.Tensor,
        critic_mask: torch.Tensor,
        global_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Returns scalar value estimate [B_env, 1] over variable 1..20 active tanks."""
        ent = self.entity_enc(critic_tokens)
        pooled = masked_mean_max_pool(ent, critic_mask)
        active_count = critic_mask.to(dtype=pooled.dtype).sum(dim=1, keepdim=True) / 20.0
        return self.value_head(torch.cat([pooled, global_vec, active_count], dim=-1))


def count_parameters(module: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
