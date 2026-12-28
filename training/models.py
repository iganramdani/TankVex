"""TankVex M3/v2 CTDE PyTorch Models: Fog-Safe Set-Based GRU Actor & Centralized Critic.

Architecture Contract (Blueprint v1.1 + M3 Lock + v2.0 C2 Upgrade):
- Actor (exported to ONNX for Android 5 Hz batch-20 inference):
    * Strictly local fog-safe inputs: self(24), terrain(16), ally(9x15) + mask,
      enemy(10x17) + mask, global(7), recurrent h_in(H).
    * Explicit class embedding from self[:, 19:23] (4 tank classes).
    * v1 default: entity_dim=48, hidden_dim=128, masked mean+max pooling.
    * v2.0 C2: entity_dim=64, hidden_dim=256, LayerNorm entity encoders,
      4-head masked cross-attention (self query -> ally/enemy tokens) + mean pool.
    * 4 multi-discrete heads: move_dir(9), speed_level(3), target_slot(12), fire_cmd(2).
- Centralized Critic (training-only, NEVER exported to Android):
    * Dynamic 1..20 tanks via permutation-invariant masked mean+max (v1) or
      4-head cross-attention + mean pooling (v2.0 C2).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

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


def masked_mean_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant masked mean pooling over entity set [B, N, D]."""
    m = mask.to(dtype=tokens.dtype).unsqueeze(-1)  # [B, N, 1]
    masked = tokens * m
    denom = m.sum(dim=1).clamp(min=1.0)
    return masked.sum(dim=1) / denom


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


class MaskedCrossAttentionPool(nn.Module):
    """ONNX opset-17 friendly multi-head cross-attention pooling (single query -> N tokens).

    Uses explicit linear projections + matmul + additive -1e4 mask + zero-entity gate
    so 0-ally/0-enemy states always emit exact zeros with zero NaN risk.
    """

    def __init__(self, query_dim: int, key_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if key_dim % num_heads != 0:
            raise ValueError(f"key_dim ({key_dim}) must be divisible by num_heads ({num_heads})")
        self.key_dim = key_dim
        self.num_heads = num_heads
        self.head_dim = key_dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.q_proj = nn.Linear(query_dim, key_dim)
        self.k_proj = nn.Linear(key_dim, key_dim)
        self.v_proj = nn.Linear(key_dim, key_dim)
        self.out_proj = nn.Linear(key_dim, key_dim)

    def forward(
        self,
        query: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pools [B, N, K] tokens conditioned on [B, Q] query with binary [B, N] mask."""
        n_slots = tokens.shape[1]
        q = self.q_proj(query).reshape(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).reshape(-1, n_slots, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).reshape(-1, n_slots, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, 1, N]
        m = mask.to(dtype=tokens.dtype)
        m_attn = m.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        scores = scores + (1.0 - m_attn) * (-1e4)
        attn = torch.softmax(scores, dim=-1) * m_attn

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(-1, self.key_dim)
        has_any = (m.sum(dim=1, keepdim=True) > 0.5).to(dtype=tokens.dtype)
        return self.out_proj(ctx) * has_any


def infer_actor_kwargs_from_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Infers TankActorNet architecture kwargs directly from a saved state_dict."""
    hidden_dim = int(sd["gru.weight_hh"].shape[1])
    entity_dim = int(sd["ally_enc.0.weight"].shape[0])
    class_embed_dim = int(sd["class_proj.weight"].shape[0])
    entity_layer_norm = "ally_enc.1.weight" in sd
    use_cross_attn = "ally_attn.q_proj.weight" in sd
    attn_heads = 4 if (entity_dim % 4 == 0) else 1
    return {
        "entity_dim": entity_dim,
        "hidden_dim": hidden_dim,
        "class_embed_dim": class_embed_dim,
        "use_cross_attn": use_cross_attn,
        "attn_heads": attn_heads,
        "entity_layer_norm": entity_layer_norm,
    }


def _build_entity_encoder(in_dim: int, entity_dim: int, layer_norm: bool) -> nn.Sequential:
    if layer_norm:
        return nn.Sequential(
            nn.Linear(in_dim, entity_dim),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            nn.Linear(entity_dim, entity_dim),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
        )
    return nn.Sequential(
        nn.Linear(in_dim, entity_dim),
        nn.GELU(),
        nn.Linear(entity_dim, entity_dim),
        nn.GELU(),
    )


class TankActorNet(nn.Module):
    """Fog-safe Set-Based Entity Encoder + GRUCell Actor for 5 Hz batch-20 inference."""

    def __init__(
        self,
        entity_dim: int = 48,
        hidden_dim: int = 128,
        class_embed_dim: int = 16,
        use_cross_attn: bool = False,
        attn_heads: int = 4,
        entity_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.entity_dim = entity_dim
        self.hidden_dim = hidden_dim
        self.class_embed_dim = class_embed_dim
        self.use_cross_attn = use_cross_attn
        self.attn_heads = attn_heads
        self.entity_layer_norm = entity_layer_norm

        self.class_proj = nn.Linear(4, class_embed_dim, bias=False)
        self.self_enc = nn.Sequential(
            nn.Linear(SELF_DIM + TERRAIN_DIM + GLOBAL_DIM + class_embed_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.ally_enc = _build_entity_encoder(ALLY_TOKEN_DIM, entity_dim, entity_layer_norm)
        self.enemy_enc = _build_entity_encoder(ENEMY_TOKEN_DIM, entity_dim, entity_layer_norm)

        if use_cross_attn:
            self.ally_attn: nn.Module | None = MaskedCrossAttentionPool(
                query_dim=96, key_dim=entity_dim, num_heads=attn_heads
            )
            self.enemy_attn: nn.Module | None = MaskedCrossAttentionPool(
                query_dim=96, key_dim=entity_dim, num_heads=attn_heads
            )
        else:
            self.ally_attn = None
            self.enemy_attn = None

        # Fuse self/terrain/global (96) + ally pooled (2*entity_dim) + enemy pooled (2*entity_dim)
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

    def arch_kwargs(self) -> Dict[str, Any]:
        return {
            "entity_dim": self.entity_dim,
            "hidden_dim": self.hidden_dim,
            "class_embed_dim": self.class_embed_dim,
            "use_cross_attn": self.use_cross_attn,
            "attn_heads": self.attn_heads,
            "entity_layer_norm": self.entity_layer_norm,
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, torch.Tensor]) -> "TankActorNet":
        kwargs = infer_actor_kwargs_from_state_dict(sd)
        net = cls(**kwargs)
        net.load_state_dict(sd)
        return net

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
        ally_emb = self.ally_enc(ally_tokens)
        enemy_emb = self.enemy_enc(enemy_tokens)

        if self.ally_attn is not None and self.enemy_attn is not None:
            a_feat = torch.cat(
                [
                    masked_mean_pool(ally_emb, ally_mask),
                    self.ally_attn(s_feat, ally_emb, ally_mask),
                ],
                dim=-1,
            )
            e_feat = torch.cat(
                [
                    masked_mean_pool(enemy_emb, enemy_mask),
                    self.enemy_attn(s_feat, enemy_emb, enemy_mask),
                ],
                dim=-1,
            )
        else:
            a_feat = masked_mean_max_pool(ally_emb, ally_mask)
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
    """Training-only Set-Based Centralized Critic supporting dynamic 1..40 tanks."""

    def __init__(
        self,
        entity_dim: int = 64,
        hidden_dim: int = 128,
        use_attn: bool = False,
        attn_heads: int = 4,
    ) -> None:
        super().__init__()
        self.entity_dim = entity_dim
        self.hidden_dim = hidden_dim
        self.use_attn = use_attn
        self.attn_heads = attn_heads

        self.entity_enc = nn.Sequential(
            nn.Linear(CRITIC_TOKEN_DIM, entity_dim),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            nn.Linear(entity_dim, entity_dim),
            nn.GELU(),
        )
        if use_attn:
            self.global_query: nn.Module | None = nn.Sequential(
                nn.Linear(GLOBAL_DIM + 1, entity_dim),
                nn.LayerNorm(entity_dim),
                nn.GELU(),
            )
            self.critic_attn: nn.Module | None = MaskedCrossAttentionPool(
                query_dim=entity_dim, key_dim=entity_dim, num_heads=attn_heads
            )
            self.value_head = nn.Sequential(
                nn.Linear(2 * entity_dim + GLOBAL_DIM + 1, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.global_query = None
            self.critic_attn = None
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
        """Returns scalar value estimate [B_env, 1] over variable 1..40 active tanks."""
        ent = self.entity_enc(critic_tokens)
        active_count = critic_mask.to(dtype=ent.dtype).sum(dim=1, keepdim=True) / 20.0
        g_ctx = torch.cat([global_vec, active_count], dim=-1)
        if self.global_query is not None and self.critic_attn is not None:
            q = self.global_query(g_ctx)
            pooled = torch.cat(
                [
                    masked_mean_pool(ent, critic_mask),
                    self.critic_attn(q, ent, critic_mask),
                ],
                dim=-1,
            )
        else:
            pooled = masked_mean_max_pool(ent, critic_mask)
        return self.value_head(torch.cat([pooled, g_ctx], dim=-1))


def count_parameters(module: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
