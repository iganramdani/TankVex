"""TankVex M4 Reproducible Kaggle GPU T4 / Local CTDE MAPPO Training Runner (v3).

Features:
- Fail-fast C ABI shared library check (builds `tank_ffi` if cargo is present; no silent fallback)
- Mirrored Team 0 / Team 1 training in BOTH BC warm-start and MAPPO rollouts (50% Team 0, 50% Team 1)
- Long-horizon credit assignment (`--gamma 0.997`, `--rollout-steps 256`)
- Behavioral Cloning warm-start (`--bc-steps 1536`, `--bc-epochs 15`) + mandatory `u00000` eval
- Layer 0 Diagnostic Telemetry (`ev`, `kl`, `cf`, `vfcf`, `agn`, `cgn`, `klbc`) on every update
- Isolated v3 stabilization flags:
  * Baker VPT KL-to-frozen-BC anchor (`--kl-bc-start`, `--kl-bc-end`, `--kl-bc-decay-end-update`)
  * Critic stability (`--value-clip-eps 0.0`, `--critic-ortho-init`)
  * Pure full-batch gradient accumulation (`--grad-accum-full-batch`, exact `minibatch=1` equiv)
- Mandatory `M4_TRAJECTORY_SUMMARY` block printed at end of run with explicit 5-gate Scorecard
  (`fire >= 0.010`, `draw <= 0.35`, `agg_wr >= 0.45`, `worst_p >= 0.30`, `stuck_step_rate <= 0.05`)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.env_ffi import (  # noqa: E402
    EXPECTED_ABI_VERSION,
    EXPECTED_OBS_SCHEMA_VERSION,
    TankVexVecEnv,
    default_lib_path,
    detect_sim_commit,
)
from training.eval_gauntlet import (  # noqa: E402
    HET_2V2_COMPS,
    PERSONALITIES,
    SEED_SUITE_VERSION,
    evaluate_gauntlet,
)
from training.mappo import (  # noqa: E402
    MAPPOConfig,
    MAPPOTrainer,
    RolloutBuffer,
    apply_horizontal_flip_actions,
    apply_horizontal_flip_obs_and_actions,
    bc_train_on_buffer,
    sample_masked_actions,
)
from training.models import (  # noqa: E402
    ACTION_MASK_DIM,
    ALLY_TOKEN_DIM,
    ENEMY_TOKEN_DIM,
    GLOBAL_DIM,
    MAX_ALLY_SLOTS,
    MAX_ENEMY_SLOTS,
    SELF_DIM,
    TERRAIN_DIM,
    TankActorNet,
    TankCentralCriticNet,
)
from training.registry import CheckpointRegistry, evaluate_promotion_gate  # noqa: E402

# Locked Full-Burn Re-Gate Scorecard thresholds (including Muse 20:56 WIB stuck_step_rate gate)
SCORECARD_MIN_FIRE = 0.010
SCORECARD_MAX_DRAW = 0.35
SCORECARD_MIN_AGG_WR = 0.45
SCORECARD_MIN_WORST_P = 0.30
SCORECARD_MAX_STUCK = 0.05


def evaluate_full_burn_scorecard(
    agg_wr: float,
    worst_p_wr: float,
    fire_rate: float,
    draw_rate: float,
    stuck_rate: float,
) -> Dict[str, bool]:
    """Evaluates the 5-metric Re-Gate Full-Burn Scorecard (fire, draw, agg_wr, worst_p, stuck)."""
    p_fire = fire_rate >= SCORECARD_MIN_FIRE
    p_draw = draw_rate <= SCORECARD_MAX_DRAW
    p_agg = agg_wr >= SCORECARD_MIN_AGG_WR
    p_worst = worst_p_wr >= SCORECARD_MIN_WORST_P
    p_stuck = stuck_rate <= SCORECARD_MAX_STUCK
    return {
        "pass_fire": p_fire,
        "pass_draw": p_draw,
        "pass_agg_wr": p_agg,
        "pass_worst_p": p_worst,
        "pass_stuck": p_stuck,
        "all_pass": bool(p_fire and p_draw and p_agg and p_worst and p_stuck),
    }


def format_trajectory_row(
    ckpt_id: str,
    agg_wr: float,
    worst_p_name: str,
    worst_p_wr: float,
    fire_rate: float,
    draw_rate: float,
    stuck_rate: float,
    last_stats: Optional[Dict[str, float]] = None,
) -> str:
    sc = evaluate_full_burn_scorecard(agg_wr, worst_p_wr, fire_rate, draw_rate, stuck_rate)
    ev = last_stats.get("explained_variance", 0.0) if last_stats else 0.0
    kl = last_stats.get("approx_kl", 0.0) if last_stats else 0.0
    vfcf = last_stats.get("vf_clip_frac", 0.0) if last_stats else 0.0
    agn = last_stats.get("actor_grad_norm", 0.0) if last_stats else 0.0
    cgn = last_stats.get("critic_grad_norm", 0.0) if last_stats else 0.0
    klbc = last_stats.get("kl_bc", 0.0) if last_stats else 0.0
    return (
        f"M4_TRAJ ckpt={ckpt_id} agg_wr={agg_wr:.4f} "
        f"worst_p={worst_p_name}({worst_p_wr:.4f}) "
        f"fire={fire_rate:.4f} draw={draw_rate:.4f} stk={stuck_rate:.4f} "
        f"ev={ev:.3f} kl={kl:.4f} vfcf={vfcf:.3f} agn={agn:.3f} cgn={cgn:.3f} "
        f"klbc={klbc:.4f} scorecard_pass={int(sc['all_pass'])}"
    )


def ensure_cdylib() -> Path:
    lib = default_lib_path(REPO_ROOT)
    if lib.exists():
        return lib
    print(f"[m4] {lib} not found; building tank_ffi release cdylib via cargo...")
    res = subprocess.run(
        ["cargo", "build", "--release", "-p", "tank_ffi"],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if res.returncode != 0 or not lib.exists():
        raise RuntimeError(
            "Failed to build libtank_ffi shared library (no silent fallback allowed). "
            "Ensure Rust toolchain is installed and run: cargo build --release -p tank_ffi"
        )
    return lib


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{device_arg}' but CUDA is unavailable (no silent CPU fallback)."
        )
    return torch.device(device_arg)


def build_team_slots(
    num_envs: int,
    n_per_team: int,
    mirror_teams: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (env_teams[E], my_slots[E, N_a], my_rep_slot[E]) for Team 0/1 mirrored training."""
    env_teams = np.array(
        [ei % 2 if mirror_teams else 0 for ei in range(num_envs)],
        dtype=np.int64,
    )
    my_slots = np.stack(
        [np.arange(int(t), 2 * n_per_team, 2, dtype=np.int64) for t in env_teams],
        axis=0,
    )
    my_rep_slot = my_slots[:, 0].copy()
    return env_teams, my_slots, my_rep_slot


def canonicalize_critic_tokens(
    critic_tokens: np.ndarray,
    critic_mask: np.ndarray,
    env_teams: np.ndarray,
) -> np.ndarray:
    """Canonicalize critic team bit (feature 14: 0=ally, 1=enemy) for mirrored Team-1 envs."""
    out = critic_tokens.copy()
    for ei in range(out.shape[0]):
        if int(env_teams[ei]) == 1:
            valid = critic_mask[ei] > 0.5
            out[ei, valid, 14] = 1.0 - out[ei, valid, 14]
    return out


def slice_team_obs(
    obs: Dict[str, np.ndarray],
    my_slots: np.ndarray,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Slices per-env controlled team observations [E, N_a, ...] supporting mirrored Team 0/1."""
    env_idx = np.arange(my_slots.shape[0], dtype=np.int64)[:, None]
    return (
        obs["self_vec"][env_idx, my_slots],
        obs["terrain"][env_idx, my_slots],
        obs["ally_tokens"][env_idx, my_slots],
        obs["ally_mask"][env_idx, my_slots].astype(np.float32),
        obs["enemy_tokens"][env_idx, my_slots],
        obs["enemy_mask"][env_idx, my_slots].astype(np.float32),
        obs["global_vec"][env_idx, my_slots],
        obs["action_masks"][env_idx, my_slots].astype(np.float32),
    )


def parse_bc_personalities(raw: str) -> Tuple[int, ...]:
    """Parses comma-separated RuleBot personality IDs in {1,2,3,4} (deduped, order-preserving)."""
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not parts:
        raise ValueError("bc_personalities must be a non-empty comma-separated list of IDs in {1,2,3,4}")
    out: List[int] = []
    for tok in parts:
        try:
            pid = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid personality ID '{tok}' in bc_personalities='{raw}'") from exc
        if pid not in (1, 2, 3, 4):
            raise ValueError(f"Personality ID {pid} out of range {{1,2,3,4}}")
        if pid not in out:
            out.append(pid)
    return tuple(out)


def collect_bc_demos(
    vec: TankVexVecEnv,
    cfg: MAPPOConfig,
    my_slots: np.ndarray,
    bc_personalities: Tuple[int, ...] = (1, 2, 3, 4),
    bc_phase_id: float = 2.0,
    bc_ff_weight: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Collects mirrored Team 0/1 fog-safe RuleBot demos from `bc_personalities` vs 4-personality opps."""
    steps = cfg.bc_steps
    e_n = cfg.num_envs
    n_a = cfg.n_per_team

    obs_buf = {
        "self_vec": np.zeros((steps, e_n, n_a, SELF_DIM), dtype=np.float32),
        "terrain": np.zeros((steps, e_n, n_a, TERRAIN_DIM), dtype=np.float32),
        "ally_tokens": np.zeros((steps, e_n, n_a, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM), dtype=np.float32),
        "ally_mask": np.zeros((steps, e_n, n_a, MAX_ALLY_SLOTS), dtype=np.float32),
        "enemy_tokens": np.zeros(
            (steps, e_n, n_a, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM), dtype=np.float32
        ),
        "enemy_mask": np.zeros((steps, e_n, n_a, MAX_ENEMY_SLOTS), dtype=np.float32),
        "global_vec": np.zeros((steps, e_n, n_a, GLOBAL_DIM), dtype=np.float32),
        "action_masks": np.zeros((steps, e_n, n_a, ACTION_MASK_DIM), dtype=np.float32),
    }
    actions_buf = np.zeros((steps, e_n, n_a, 4), dtype=np.int64)
    dones_buf = np.zeros((steps, e_n), dtype=np.float32)

    rng = np.random.default_rng(cfg.bc_seed)
    demo_p = [int(bc_personalities[i % len(bc_personalities)]) for i in range(e_n)]
    opp_p = [1 + ((i + 1) % 4) for i in range(e_n)]
    seeds = [int(cfg.bc_seed * 1000 + i) for i in range(e_n)]
    init_obs_list: List[Dict[str, np.ndarray]] = []
    for ei, env in enumerate(vec.envs):
        init_map_id = ei % 3
        init_comp_mode = HET_2V2_COMPS[(ei // 3) % len(HET_2V2_COMPS)][0]
        ob_i, _ = env.reset(
            seed=seeds[ei],
            map_id=init_map_id,
            comp_mode=init_comp_mode,
            n_per_team=n_a,
            phase_id=bc_phase_id,
            ff_weight=bc_ff_weight,
            opponent=f"bc_rule_bot_{opp_p[ei]}",
        )
        init_obs_list.append(ob_i)
    obs = {k: np.stack([o[k] for o in init_obs_list], axis=0) for k in init_obs_list[0]}

    for t in range(steps):
        s_v, ter, a_t, a_m, e_t, e_m, g_v, am = slice_team_obs(obs, my_slots)
        obs_buf["self_vec"][t] = s_v
        obs_buf["terrain"][t] = ter
        obs_buf["ally_tokens"][t] = a_t
        obs_buf["ally_mask"][t] = a_m
        obs_buf["enemy_tokens"][t] = e_t
        obs_buf["enemy_mask"][t] = e_m
        obs_buf["global_vec"][t] = g_v
        obs_buf["action_masks"][t] = am

        max_tanks_bc = int(obs["self_vec"].shape[1])
        full_actions = np.zeros((e_n, max_tanks_bc, 4), dtype=np.uint8)
        for ei, env in enumerate(vec.envs):
            rb_opp = env.rule_bot_actions(personality_mode=opp_p[ei]).copy()
            rb_demo = env.rule_bot_actions(personality_mode=demo_p[ei]).copy()
            full_actions[ei] = rb_opp
            full_actions[ei, my_slots[ei]] = rb_demo[my_slots[ei]]
            actions_buf[t, ei] = rb_demo[my_slots[ei]]

        next_obs, _, dones, _ = vec.step(full_actions, ticks_per_step=6)
        dones_buf[t] = dones.astype(np.float32)

        for ei in range(e_n):
            if dones[ei]:
                demo_p[ei] = int(bc_personalities[int(rng.integers(0, len(bc_personalities)))])
                opp_p[ei] = int(rng.integers(1, 5))
                comp_mode = HET_2V2_COMPS[int(rng.integers(0, len(HET_2V2_COMPS)))][0]
                new_seed = int(rng.integers(1, 2**31 - 1))
                reset_ob, _ = vec.envs[ei].reset(
                    seed=new_seed,
                    map_id=int(rng.integers(0, 3)),
                    comp_mode=comp_mode,
                    n_per_team=n_a,
                    phase_id=bc_phase_id,
                    ff_weight=bc_ff_weight,
                    opponent=f"bc_rule_bot_{opp_p[ei]}",
                )
                for k in next_obs:
                    next_obs[k][ei] = reset_ob[k]
        obs = next_obs

    return obs_buf, actions_buf, dones_buf


def write_run_manifest(
    registry_dir: Path,
    sim_commit: str,
    cfg: MAPPOConfig,
    args: argparse.Namespace,
) -> Path:
    """Persist full reproducible run manifest (params + code SHA-256 + seeds + sim_commit)."""
    registry_dir.mkdir(parents=True, exist_ok=True)
    tracked_files = (
        "training/mappo.py",
        "training/models.py",
        "training/train_m4_kaggle.py",
        "training/eval_gauntlet.py",
        "training/registry.py",
    )
    code_sha256: Dict[str, str] = {}
    for rel in tracked_files:
        fp = REPO_ROOT / rel
        if fp.is_file():
            code_sha256[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    cli_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
    }
    payload = {
        "sim_commit": sim_commit,
        "seed": int(cfg.seed),
        "bc_seed": int(cfg.bc_seed),
        "fail_fast_gates": bool(getattr(args, "fail_fast_gates", False)),
        "bc_only": bool(getattr(args, "bc_only", False)),
        "bc_personalities": getattr(args, "bc_personalities", "1,2,3,4"),
        "bc_phase_id": float(getattr(args, "bc_phase_id", 2.0)),
        "bc_ff_weight": float(getattr(args, "bc_ff_weight", 1.0)),
        "eval_rulebot_expert": getattr(args, "eval_rulebot_expert", None),
        "eval_stochastic": bool(getattr(args, "eval_stochastic", False)),
        "eval_phase_id": float(getattr(args, "eval_phase_id", 2.0)),
        "eval_ff_weight": float(getattr(args, "eval_ff_weight", 1.0)),
        "save_bc_ckpt": getattr(args, "save_bc_ckpt", None),
        "load_bc_ckpt": getattr(args, "load_bc_ckpt", None),
        "code_sha256": code_sha256,
        "mappo_config": cfg.to_dict(),
        "cli_args": cli_args,
    }
    out_path = registry_dir / "run_manifest.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def check_post_bc_gate(bc_stats: Dict[str, float], max_loss: float = 1e4) -> Optional[str]:
    """Stage 1 hard numerical guard after BC warm-start."""
    li = float(bc_stats.get("bc_loss_init", 0.0))
    lf = float(bc_stats.get("bc_loss_final", 0.0))
    if not (math.isfinite(li) and math.isfinite(lf)):
        return f"non_finite_bc_loss(init={li}, final={lf})"
    if li > max_loss or lf > max_loss:
        return f"bc_loss_exceeded_guard(init={li:.2f}, final={lf:.2f}, limit={max_loss:.1f})"
    return None


def check_u00000_gate(
    audit: Dict[str, Any],
    max_stuck: float = 0.25,
    min_fire: float = 0.010,
) -> Optional[str]:
    """Stage 2 behavioral health gate at u00000 (pure BC baseline before MAPPO)."""
    stk = float(audit.get("stuck_step_rate", 0.0))
    fire = float(audit.get("fire_utilization_rate", 0.0))
    reasons: List[str] = []
    if stk > max_stuck:
        reasons.append(f"stuck={stk:.4f}>{max_stuck:.2f}")
    if fire < min_fire:
        reasons.append(f"fire={fire:.4f}<{min_fire:.3f}")
    return "; ".join(reasons) if reasons else None


def reset_mappo_rollout_envs(
    vec: Any,
    cfg: MAPPOConfig,
    seeds: List[int],
    env_personalities: List[int],
    phase_id: float = 2.0,
    ff_weight: float = 1.0,
    procedural_map_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Reset MAPPO rollout envs with tick-0 3x3 (map_id, comp_mode) coverage or procedural mix."""
    init_obs_list: List[Dict[str, np.ndarray]] = []
    for ei, env in enumerate(vec.envs):
        if procedural_map_prob > 0.0 and (
            (rng is not None and float(rng.random()) < procedural_map_prob)
            or (rng is None and ((ei + 1) / max(1, len(vec.envs))) <= procedural_map_prob)
        ):
            init_map_id = 3
        else:
            init_map_id = ei % 3
        init_comp_mode = HET_2V2_COMPS[(ei // 3) % len(HET_2V2_COMPS)][0]
        ob_i, _ = env.reset(
            seed=seeds[ei],
            map_id=init_map_id,
            comp_mode=init_comp_mode,
            n_per_team=cfg.n_per_team,
            phase_id=phase_id,
            ff_weight=ff_weight,
            opponent=f"rule_bot_{env_personalities[ei]}",
        )
        init_obs_list.append(ob_i)
    return {k: np.stack([o[k] for o in init_obs_list], axis=0) for k in init_obs_list[0]}


def compute_active_stuck_penalty(
    next_self_vec: np.ndarray,
    move_dirs: np.ndarray,
    ep_acc: np.ndarray,
    weight: float,
    cap: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-env active-stuck penalty averaged over alive controlled agents, with per-episode cap."""
    e_n = next_self_vec.shape[0]
    if weight <= 0.0:
        return np.zeros(e_n, dtype=np.float32), np.zeros(e_n, dtype=np.bool_)
    alive = (next_self_vec[:, :, 11] > 0.5) & (next_self_vec[:, :, 12] < 0.5)
    active_stuck = alive & (next_self_vec[:, :, 16] > 0.2) & (move_dirs < 8)
    alive_cnt = np.maximum(alive.sum(axis=1), 1)
    stuck_frac = active_stuck.sum(axis=1).astype(np.float32) / alive_cnt.astype(np.float32)
    raw_pen = (weight * stuck_frac).astype(np.float32)
    if cap > 0.0:
        rem = np.maximum(0.0, cap - ep_acc)
        applied = np.minimum(raw_pen, rem).astype(np.float32)
        ep_acc += applied
        cap_hit = ep_acc >= (cap - 1e-7)
    else:
        applied = raw_pen
        ep_acc += applied
        cap_hit = np.zeros(e_n, dtype=np.bool_)
    return (-applied).astype(np.float32), cap_hit


class PFSPTracker:
    """Stratified Prioritized Fictitious Self-Play opponent tracker over RuleBot personalities 1..4."""

    PERSONALITIES = (1, 2, 3, 4)

    def __init__(
        self,
        alpha: float = 0.05,
        power: float = 1.5,
        eps: float = 0.05,
        min_envs_per_p: int = 2,
    ) -> None:
        self.alpha = float(alpha)
        self.power = float(power)
        self.eps = float(eps)
        self.min_envs_per_p = int(min_envs_per_p)
        self.ema_wr: Dict[int, float] = {p: 0.5 for p in self.PERSONALITIES}

    def record_episode(self, personality: int, won: bool) -> None:
        """Updates EMA win rate for `personality` (draws count as 0.0 non-win)."""
        p = int(personality)
        if p in self.ema_wr:
            y = 1.0 if won else 0.0
            self.ema_wr[p] = (1.0 - self.alpha) * self.ema_wr[p] + self.alpha * y

    def weights(self) -> np.ndarray:
        """Returns unnormalized PFSP weights w_i = (1 - wr_i)^power + eps for p=1..4."""
        return np.array(
            [(max(0.0, 1.0 - self.ema_wr[p]) ** self.power) + self.eps for p in self.PERSONALITIES],
            dtype=np.float64,
        )

    def sample_next(
        self, current_envs: List[int], replace_idx: int, rng: np.random.Generator
    ) -> int:
        """Samples next opponent personality while enforcing hard-floor `min_envs_per_p`."""
        n_envs = len(current_envs)
        counts = {p: 0 for p in self.PERSONALITIES}
        for i, p in enumerate(current_envs):
            if i != replace_idx and p in counts:
                counts[p] += 1
        w = self.weights()
        if self.min_envs_per_p > 0 and 4 * self.min_envs_per_p <= n_envs:
            deficit = [p for p in self.PERSONALITIES if counts[p] < self.min_envs_per_p]
            if deficit:
                # Pick under-represented personality with highest PFSP weight
                best_p = max(deficit, key=lambda p: (self.min_envs_per_p - counts[p], w[p - 1]))
                return int(best_p)
        probs = w / w.sum()
        return int(rng.choice(self.PERSONALITIES, p=probs))

    def format_wr(self) -> str:
        return (
            f"B:{self.ema_wr[1]:.2f}/F:{self.ema_wr[2]:.2f}/"
            f"D:{self.ema_wr[3]:.2f}/S:{self.ema_wr[4]:.2f}"
        )


class LeagueLitePool:
    """Stratified League-Lite opponent pool: frozen snapshots + current self-play + RuleBot anchors."""

    def __init__(
        self,
        num_envs: int,
        initial_actor: TankActorNet,
        device: torch.device,
        frozen_envs: int = 4,
        self_envs: int = 2,
        rulebot_envs: int = 2,
        snapshot_wr_gate: float = 0.60,
        max_snapshots: int = 8,
    ) -> None:
        if frozen_envs + self_envs + rulebot_envs != num_envs:
            raise ValueError(
                f"LeagueLitePool env split ({frozen_envs}+{self_envs}+{rulebot_envs}) != num_envs ({num_envs})"
            )
        self.roles: List[str] = (
            ["frozen"] * frozen_envs + ["self"] * self_envs + ["rulebot"] * rulebot_envs
        )
        self.snapshot_wr_gate = float(snapshot_wr_gate)
        self.max_snapshots = int(max_snapshots)
        self.device = device
        self.pfsp_alpha = 0.15
        self.pfsp_power = 2.0
        self.pfsp_eps = 0.05
        self.snapshots: List[TankActorNet] = []
        self.snap_ema_wr: List[float] = []
        self.add_snapshot(initial_actor)
        self.env_snap_idx: List[int] = [0] * num_envs
        self.pool_wins = 0
        self.pool_games = 0

    def role_counts(self) -> Tuple[int, int, int]:
        return (
            sum(1 for r in self.roles if r == "frozen"),
            sum(1 for r in self.roles if r == "self"),
            sum(1 for r in self.roles if r == "rulebot"),
        )

    def rebalance_roles(self, target_role: str, delta: int = 2, min_per_role: int = 2) -> Tuple[int, int, int]:
        n = len(self.roles)
        floor = min(int(min_per_role), max(1, n // 4))
        counts = {
            "frozen": sum(1 for r in self.roles if r == "frozen"),
            "self": sum(1 for r in self.roles if r == "self"),
            "rulebot": sum(1 for r in self.roles if r == "rulebot"),
        }
        if target_role not in counts:
            return counts["frozen"], counts["self"], counts["rulebot"]
        others = [r for r in ("frozen", "self", "rulebot") if r != target_role]
        # Donate from the largest donor(s) above floor
        for _ in range(int(delta)):
            donors = [r for r in others if counts[r] > floor]
            if not donors:
                break
            donor = max(donors, key=lambda r: counts[r])
            counts[donor] -= 1
            counts[target_role] += 1
        self.roles = (
            ["frozen"] * counts["frozen"]
            + ["self"] * counts["self"]
            + ["rulebot"] * counts["rulebot"]
        )
        return counts["frozen"], counts["self"], counts["rulebot"]

    def add_snapshot(self, actor: TankActorNet) -> None:
        snap = TankActorNet(**actor.arch_kwargs()).to(self.device)
        snap.load_state_dict({k: v.detach().clone() for k, v in actor.state_dict().items()})
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.snapshots.append(snap)
        self.snap_ema_wr.append(0.5)
        if len(self.snapshots) > self.max_snapshots:
            # Always keep snapshot[0] (initial u00200 anchor), evict oldest intermediate
            self.snapshots.pop(1)
            self.snap_ema_wr.pop(1)

    def record_pool_episode(self, won: bool, snap_idx: Optional[int] = None) -> None:
        self.pool_games += 1
        if won:
            self.pool_wins += 1
        if snap_idx is not None and 0 <= snap_idx < len(self.snap_ema_wr):
            a = self.pfsp_alpha
            self.snap_ema_wr[snap_idx] = (1.0 - a) * self.snap_ema_wr[snap_idx] + a * (1.0 if won else 0.0)

    def maybe_add_snapshot(self, actor: TankActorNet, min_games: int = 4, promoted: bool = False) -> Tuple[bool, float]:
        wr = self.pool_wins / max(1, self.pool_games)
        added = False
        if self.pool_games >= min_games:
            if wr >= self.snapshot_wr_gate or promoted:
                self.add_snapshot(actor)
                added = True
            self.pool_wins = 0
            self.pool_games = 0
        elif promoted:
            # Enqueue promoted gauntlet champions even if < min_games finished in window
            self.add_snapshot(actor)
            added = True
        return added, wr

    def sample_snapshot_idx(self, rng: np.random.Generator) -> int:
        n = len(self.snapshots)
        if n <= 1:
            return 0
        w = np.array([(1.0 - float(ema)) ** self.pfsp_power + self.pfsp_eps for ema in self.snap_ema_wr], dtype=np.float64)
        p = w / np.sum(w)
        return int(rng.choice(n, p=p))


def check_midrun_pruner_gate(
    audit: Dict[str, Any],
    last_stats: Optional[Dict[str, float]],
    min_fire: float = 0.002,
    max_ammo0: int = 30,
    min_ev: float = -0.5,
    max_stuck: float = 0.35,
) -> Optional[str]:
    """Stage 3 mid-run pruner (e.g. u00050) to abort dead/collapsed arms early."""
    fire = float(audit.get("fire_utilization_rate", 0.0))
    ammo0 = int(audit.get("disabled_by_ammo_count", 0))
    stuck = float(audit.get("stuck_step_rate", 0.0))
    reasons: List[str] = []
    if fire < min_fire:
        reasons.append(f"fire={fire:.4f}<{min_fire:.4f}")
    if ammo0 >= max_ammo0:
        reasons.append(f"ammo0={ammo0}>={max_ammo0}")
    if stuck > max_stuck:
        reasons.append(f"stuck={stuck:.4f}>{max_stuck:.2f}")
    if last_stats is not None:
        ev = float(last_stats.get("explained_variance", 0.0))
        if not math.isfinite(ev) or ev < min_ev:
            reasons.append(f"ev={ev:.3f}<{min_ev:.2f}")
    return "; ".join(reasons) if reasons else None


def _print_trajectory_summary(trajectory_rows: List[str]) -> None:
    print("=== M4_TRAJECTORY_SUMMARY ===", flush=True)
    for row in trajectory_rows:
        print(row, flush=True)
    print("=== END_M4_TRAJECTORY_SUMMARY ===", flush=True)


def run_and_register_gauntlet(
    update_step: int,
    trainer: MAPPOTrainer,
    cfg: MAPPOConfig,
    device: torch.device,
    registry: CheckpointRegistry,
    sim_commit: str,
    args: argparse.Namespace,
    trajectory_rows: List[str],
    last_stats: Optional[Dict[str, float]] = None,
    rule_bot_personalities: Optional[Tuple[int, ...]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Path]:
    prev_champ: Optional[TankActorNet] = None
    if rule_bot_personalities is None:
        champ_path = registry.latest_champion_weights()
        if champ_path is not None:
            c_state = torch.load(str(champ_path), map_location=device, weights_only=False)
            prev_champ = TankActorNet.from_state_dict(c_state["actor"]).to(device)

    eval_det = not bool(getattr(args, "eval_stochastic", False))
    eval_ph = float(getattr(args, "eval_phase_id", 2.0))
    eval_ff = float(getattr(args, "eval_ff_weight", 1.0))
    t_g = time.perf_counter()
    metrics, audit, replays = evaluate_gauntlet(
        actor=None if rule_bot_personalities is not None else trainer.actor,
        device=device,
        seeds=tuple(range(1001, 1001 + args.eval_seeds)),
        n_per_team=cfg.n_per_team,
        opponent_actor=prev_champ,
        batch_size=args.eval_batch_size,
        deterministic=eval_det,
        phase_id=eval_ph,
        ff_weight=eval_ff,
        rule_bot_personalities=rule_bot_personalities,
    )
    gauntlet_s = time.perf_counter() - t_g
    gate = evaluate_promotion_gate(
        metrics,
        prev_champion_wr=metrics["vs_prev_champion_win_rate"],
        behavior_audit=audit,
    )
    if rule_bot_personalities is not None:
        gate["promoted"] = False
        rb_tag = "".join(str(x) for x in rule_bot_personalities)
        ckpt_id = f"m4_expert_rb{rb_tag}_{sim_commit}"
        reg_state: Dict[str, Any] = {
            "eval_actor_mode": metrics["eval_actor_mode"],
            "rule_bot_personalities": list(rule_bot_personalities),
        }
    else:
        ckpt_id = f"m4_u{int(update_step):05d}_{sim_commit}"
        reg_state = trainer.state_dict()
    manifest_path = registry.register(
        ckpt_id=ckpt_id,
        trainer_state=reg_state,
        sim_commit=sim_commit,
        abi_version=EXPECTED_ABI_VERSION,
        obs_schema_version=EXPECTED_OBS_SCHEMA_VERSION,
        config=cfg.to_dict(),
        seed_suite_version=SEED_SUITE_VERSION,
        opponent_pool=list(PERSONALITIES.keys()),
        gauntlet_metrics=metrics,
        behavior_audit=audit,
        replay_samples=replays,
        promotion_gate=gate,
    )
    stuck_rate = float(audit.get("stuck_step_rate", 0.0))
    active_stuck_rate = float(audit.get("active_stuck_step_rate", stuck_rate))
    traj_line = format_trajectory_row(
        ckpt_id=ckpt_id,
        agg_wr=float(metrics["aggregate_win_rate"]),
        worst_p_name=str(gate["worst_personality"]),
        worst_p_wr=float(gate["worst_personality_win_rate"]),
        fire_rate=float(audit["fire_utilization_rate"]),
        draw_rate=float(metrics["draw_rate"]),
        stuck_rate=stuck_rate,
        last_stats=last_stats,
    )
    trajectory_rows.append(traj_line)
    wall_lt50m_pct = float(audit.get("wall_lt50m_pct", 0.0))
    print(
        f"M4_GAUNTLET ckpt={ckpt_id} agg_wr={metrics['aggregate_win_rate']:.3f} "
        f"worst_p={gate['worst_personality']}({gate['worst_personality_win_rate']:.3f}) "
        f"fire={audit['fire_utilization_rate']:.4f} draw={metrics['draw_rate']:.3f} "
        f"stk={stuck_rate:.4f} astk={active_stuck_rate:.4f} wall50={wall_lt50m_pct:.1f}% "
        f"eval_det={int(eval_det)} eval_ph={eval_ph:.1f} eval_ff={eval_ff:.1f} "
        f"promoted={gate['promoted']} gauntlet_s={gauntlet_s:.2f} "
        f"manifest={manifest_path}",
        flush=True,
    )
    if gate["promoted"] and args.export_onnx_on_promote:
        from training.export_onnx import export_and_benchmark

        onnx_out = manifest_path.parent / "tank_actor_b20_fp32.onnx"
        export_and_benchmark(onnx_out, batch_size=20, hidden_dim=cfg.hidden_dim, actor=trainer.actor)
    return metrics, audit, gate, manifest_path


def train_m4(args: argparse.Namespace) -> None:
    ensure_cdylib()
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = MAPPOConfig(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        n_per_team=args.n_per_team,
        gamma=args.gamma,
        clip_eps=args.clip_eps,
        value_clip_eps=args.value_clip_eps,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.num_minibatches,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        entropy_start=args.entropy_start,
        entropy_end=args.entropy_end,
        critic_warmup_updates=args.warmup_updates,
        ff_weight=args.ff_weight,
        draw_penalty=args.draw_penalty,
        bc_steps=args.bc_steps if args.resume is None else 0,
        bc_epochs=args.bc_epochs if args.resume is None else 0,
        bc_lr=args.bc_lr,
        bc_seed=args.bc_seed,
        mirror_teams=True,
        seed=args.seed,
        kl_bc_start=args.kl_bc_start,
        kl_bc_end=args.kl_bc_end,
        kl_bc_decay_end_update=args.kl_bc_decay_end_update,
        hidden_dim=args.hidden_dim,
        critic_ortho_init=args.critic_ortho_init,
        grad_accum_full_batch=args.grad_accum_full_batch,
        normalize_advantages=not bool(args.no_adv_norm),
        entity_dim=args.entity_dim,
        use_cross_attn=args.use_cross_attn,
        attn_heads=args.attn_heads,
        entity_layer_norm=args.entity_layer_norm,
        critic_entity_dim=args.critic_entity_dim,
        critic_hidden_dim=args.critic_hidden_dim,
        critic_use_attn=args.critic_use_attn,
        bptt_chunk_len=args.bptt_chunk_len,
        fix_value_norm=args.fix_value_norm,
        auto_pilot=bool(args.auto_pilot),
        target_kl_per_head=float(args.target_kl_per_head),
        auto_lr_min=float(args.auto_lr_min),
        auto_lr_max=float(args.auto_lr_max),
        auto_ent_min=float(args.auto_ent_min),
        auto_ent_max=float(args.auto_ent_max),
    )

    actor = TankActorNet(
        entity_dim=cfg.entity_dim,
        hidden_dim=cfg.hidden_dim,
        use_cross_attn=cfg.use_cross_attn,
        attn_heads=cfg.attn_heads,
        entity_layer_norm=cfg.entity_layer_norm,
    )
    critic = TankCentralCriticNet(
        entity_dim=cfg.critic_entity_dim,
        hidden_dim=cfg.critic_hidden_dim,
        use_attn=cfg.critic_use_attn,
        attn_heads=cfg.attn_heads,
    )
    trainer = MAPPOTrainer(actor, critic, cfg, device)

    relay_latest_path: Optional[Path] = (
        (Path(args.relay_dir) / "relay_latest.pt") if args.relay_dir else None
    )
    resumed_from_relay = False
    relay_extra_snaps: List[Dict[str, Any]] = []
    ap_best_anchor_wr = -1.0
    ap_best_anchor_state: Optional[Dict[str, Any]] = None
    ap_strikes = 0
    ap_cooldown = 0
    ap_rollbacks_used = 0

    def _clone_state_cpu(sd: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in sd.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().cpu().clone()
            elif isinstance(v, dict):
                out[k] = _clone_state_cpu(v)
            elif isinstance(v, list):
                out[k] = [x.detach().cpu().clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in v]
            else:
                out[k] = copy.deepcopy(v)
        return out

    def _save_relay_atomic(league_obj: Any) -> None:
        if relay_latest_path is None:
            return
        relay_latest_path.parent.mkdir(parents=True, exist_ok=True)
        learned_snaps: List[Dict[str, Any]] = []
        if league_obj is not None and len(league_obj.snapshots) > 1:
            for s_mod in league_obj.snapshots[1:]:
                learned_snaps.append({k: v.detach().cpu() for k, v in s_mod.state_dict().items()})
        payload = {
            "trainer": trainer.state_dict(),
            "ap_rollback": {
                "best_anchor_wr": float(ap_best_anchor_wr),
                "best_anchor_state": ap_best_anchor_state,
                "strikes": int(ap_strikes),
                "cooldown": int(ap_cooldown),
                "rollbacks_used": int(ap_rollbacks_used),
            },
            "league_learned_snaps": learned_snaps,
            "sim_commit": sim_commit,
        }
        tmp_path = relay_latest_path.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(relay_latest_path))
        print(
            f"M4_RELAY_SAVED path={relay_latest_path} step={trainer.update_step} "
            f"lr={trainer.current_actor_lr:.2e} ec={trainer.current_ent_coef:.5f} "
            f"snaps={len(learned_snaps)}",
            flush=True,
        )

    if args.resume is not None:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        trainer.load_state_dict(ckpt["trainer"] if isinstance(ckpt, dict) and "trainer" in ckpt else ckpt)
        if not cfg.auto_pilot:
            for pg in trainer.actor_opt.param_groups:
                pg["lr"] = cfg.actor_lr
            for pg in trainer.critic_opt.param_groups:
                pg["lr"] = cfg.critic_lr
            trainer.current_actor_lr = float(cfg.actor_lr)
            trainer.current_critic_lr = float(cfg.critic_lr)
        print(
            f"[m4] Resumed from {ckpt_path} at update_step={trainer.update_step} "
            f"actor_lr={trainer.current_actor_lr:.2e} critic_lr={trainer.current_critic_lr:.2e}",
            flush=True,
        )
    elif relay_latest_path is not None and relay_latest_path.is_file():
        r_ckpt = torch.load(str(relay_latest_path), map_location=device, weights_only=False)
        trainer.load_state_dict(r_ckpt["trainer"] if isinstance(r_ckpt, dict) and "trainer" in r_ckpt else r_ckpt)
        rb = r_ckpt.get("ap_rollback") if isinstance(r_ckpt, dict) else None
        if isinstance(rb, dict):
            ap_best_anchor_wr = float(rb.get("best_anchor_wr", -1.0))
            ap_best_anchor_state = rb.get("best_anchor_state")
            ap_strikes = int(rb.get("strikes", 0))
            ap_cooldown = int(rb.get("cooldown", 0))
            ap_rollbacks_used = int(rb.get("rollbacks_used", 0))
        if isinstance(r_ckpt, dict) and isinstance(r_ckpt.get("league_learned_snaps"), list):
            relay_extra_snaps = r_ckpt["league_learned_snaps"]
        resumed_from_relay = True
        print(
            f"M4_RELAY_RESUMED path={relay_latest_path} step={trainer.update_step} "
            f"lr={trainer.current_actor_lr:.2e} ec={trainer.current_ent_coef:.5f} "
            f"rollbacks={ap_rollbacks_used} extra_snaps={len(relay_extra_snaps)}",
            flush=True,
        )

    registry = CheckpointRegistry(Path(args.registry_dir))
    sim_commit = detect_sim_commit(REPO_ROOT)
    manifest_run_path = write_run_manifest(Path(args.registry_dir), sim_commit, cfg, args)
    print(f"M4_RUN_MANIFEST path={manifest_run_path} sim_commit={sim_commit} fail_fast={int(args.fail_fast_gates)}", flush=True)

    vec = TankVexVecEnv(num_envs=cfg.num_envs)
    max_tanks = int(vec.envs[0].layout.max_tanks)
    buf = RolloutBuffer(
        cfg.rollout_steps, cfg.num_envs, cfg.n_per_team, cfg.hidden_dim, max_tanks=max_tanks
    )
    env_teams, my_slots, my_rep_slot = build_team_slots(
        cfg.num_envs, cfg.n_per_team, mirror_teams=cfg.mirror_teams
    )
    env_idx_1d = np.arange(cfg.num_envs, dtype=np.int64)
    trajectory_rows: List[str] = []
    screen_records: List[Dict[str, Any]] = []
    last_stats: Optional[Dict[str, float]] = None

    try:
        if args.eval_rulebot_expert is not None:
            rb_expert = parse_bc_personalities(args.eval_rulebot_expert)
            run_and_register_gauntlet(
                0,
                trainer,
                cfg,
                device,
                registry,
                sim_commit,
                args,
                trajectory_rows,
                None,
                rule_bot_personalities=rb_expert,
            )
            _print_trajectory_summary(trajectory_rows)
            return

        if args.load_bc_ckpt is not None and args.resume is None and not resumed_from_relay:
            bc_path = Path(args.load_bc_ckpt)
            if not bc_path.is_file():
                raise FileNotFoundError(f"BC checkpoint not found: {bc_path}")
            bc_payload = torch.load(str(bc_path), map_location=device, weights_only=False)
            trainer.actor.load_state_dict(bc_payload["actor"])
            if cfg.kl_bc_start > 0.0 or cfg.kl_bc_end > 0.0:
                trainer.snapshot_bc_actor()
            print(
                f"M4_BC_LOADED path={bc_path} bc_seed={bc_payload.get('bc_seed')} "
                f"kl_bc_anchor={int(trainer.bc_actor is not None)}",
                flush=True,
            )
            if not args.skip_u00000_eval:
                _, audit0, _, _ = run_and_register_gauntlet(
                    0, trainer, cfg, device, registry, sim_commit, args, trajectory_rows, None
                )
                if args.fail_fast_gates:
                    reason = check_u00000_gate(audit0)
                    if reason is not None:
                        print(f"M4_FAIL_FAST_ABORT stage=u00000 reason={reason}", flush=True)
                        _print_trajectory_summary(trajectory_rows)
                        sys.exit(2)
            if args.bc_only:
                _print_trajectory_summary(trajectory_rows)
                return
        elif cfg.bc_steps > 0 and cfg.bc_epochs > 0 and args.resume is None and not resumed_from_relay:
            bc_personalities = parse_bc_personalities(args.bc_personalities)
            bc_p_str = ",".join(str(x) for x in bc_personalities)
            t_bc = time.perf_counter()
            bc_obs, bc_acts, bc_dones = collect_bc_demos(
                vec,
                cfg,
                my_slots,
                bc_personalities=bc_personalities,
                bc_phase_id=args.bc_phase_id,
                bc_ff_weight=args.bc_ff_weight,
            )
            bc_stats = bc_train_on_buffer(
                actor=trainer.actor,
                obs_buf=bc_obs,
                actions_buf=bc_acts,
                dones_buf=bc_dones,
                device=device,
                epochs=cfg.bc_epochs,
                lr=cfg.bc_lr,
                num_minibatches=cfg.num_minibatches,
                max_grad_norm=cfg.max_grad_norm,
                max_loss_guard=1e4,
            )
            if cfg.kl_bc_start > 0.0 or cfg.kl_bc_end > 0.0:
                trainer.snapshot_bc_actor()
            bc_wall_s = time.perf_counter() - t_bc
            print(
                f"M4_BC_WARMSTART steps={cfg.bc_steps} epochs={cfg.bc_epochs} seed={cfg.bc_seed} "
                f"bc_p={bc_p_str} bc_ph={args.bc_phase_id:.1f} bc_ff={args.bc_ff_weight:.1f} "
                f"mirror=1 kl_bc_anchor={int(trainer.bc_actor is not None)} "
                f"loss_init={bc_stats['bc_loss_init']:.4f} "
                f"loss_final={bc_stats['bc_loss_final']:.4f} "
                f"acc_move={bc_stats['bc_acc_move']:.3f} "
                f"acc_speed={bc_stats['bc_acc_speed']:.3f} "
                f"acc_target={bc_stats['bc_acc_target']:.3f} "
                f"acc_fire={bc_stats['bc_acc_fire']:.3f} "
                f"ill_m={bc_stats['bc_illegal_frac_move']:.3f} "
                f"ill_s={bc_stats['bc_illegal_frac_speed']:.3f} "
                f"ill_t={bc_stats['bc_illegal_frac_target']:.3f} "
                f"ill_f={bc_stats['bc_illegal_frac_fire']:.3f} bc_wall_s={bc_wall_s:.2f}",
                flush=True,
            )
            post_bc_err = check_post_bc_gate(bc_stats, max_loss=1e4)
            if post_bc_err is not None:
                print(f"M4_FAIL_FAST_ABORT stage=post_bc reason={post_bc_err}", flush=True)
                sys.exit(2)
            if args.save_bc_ckpt is not None:
                bc_out = Path(args.save_bc_ckpt)
                bc_out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "actor": trainer.actor.state_dict(),
                        "bc_stats": bc_stats,
                        "bc_seed": cfg.bc_seed,
                        "bc_personalities": bc_personalities,
                        "sim_commit": sim_commit,
                    },
                    str(bc_out),
                )
                print(f"M4_BC_SAVED path={bc_out}", flush=True)
            if not args.skip_u00000_eval:
                _, audit0, _, _ = run_and_register_gauntlet(
                    0, trainer, cfg, device, registry, sim_commit, args, trajectory_rows, None
                )
                if args.fail_fast_gates:
                    reason = check_u00000_gate(audit0)
                    if reason is not None:
                        print(f"M4_FAIL_FAST_ABORT stage=u00000 reason={reason}", flush=True)
                        _print_trajectory_summary(trajectory_rows)
                        sys.exit(2)
            if args.bc_only:
                _print_trajectory_summary(trajectory_rows)
                return

        rng = np.random.default_rng(args.seed)
        env_personalities = [1 + (i % 4) for i in range(cfg.num_envs)]
        pfsp = (
            PFSPTracker(
                alpha=args.pfsp_alpha,
                power=args.pfsp_power,
                eps=args.pfsp_eps,
                min_envs_per_p=args.pfsp_min_envs_per_p,
            )
            if args.pfsp
            else None
        )
        seeds = [int(args.seed * 1000 + i) for i in range(cfg.num_envs)]
        hflip_prob = float(getattr(args, "hflip_prob", 0.0))
        procedural_map_prob = float(getattr(args, "procedural_map_prob", 0.0))
        env_hflip = np.array(
            [bool(rng.random() < hflip_prob) for _ in range(cfg.num_envs)], dtype=bool
        )
        obs = reset_mappo_rollout_envs(
            vec=vec,
            cfg=cfg,
            seeds=seeds,
            env_personalities=env_personalities,
            phase_id=2.0,
            ff_weight=cfg.ff_weight,
            procedural_map_prob=procedural_map_prob,
            rng=rng,
        )
        h_state = torch.zeros(
            (cfg.num_envs, cfg.n_per_team, cfg.hidden_dim), dtype=torch.float32, device=device
        )
        opp_slots = np.stack(
            [np.arange(1 - int(t), 2 * cfg.n_per_team, 2, dtype=np.int64) for t in env_teams],
            axis=0,
        )
        opp_h_state = torch.zeros(
            (cfg.num_envs, cfg.n_per_team, cfg.hidden_dim), dtype=torch.float32, device=device
        )
        league_init_actor = trainer.actor
        extra_init_actors: List[TankActorNet] = []
        if args.league_lite and args.league_init_snapshot is not None:
            snap_paths = [p.strip() for p in str(args.league_init_snapshot).split(",") if p.strip()]
            for si_idx, sp in enumerate(snap_paths):
                snap_ckpt = torch.load(sp, map_location=device, weights_only=False)
                snap_state = snap_ckpt["actor"] if isinstance(snap_ckpt, dict) and "actor" in snap_ckpt else snap_ckpt
                s_actor = TankActorNet.from_state_dict(snap_state).to(device)
                s_actor.eval()
                if si_idx == 0:
                    league_init_actor = s_actor
                    print(f"[M4_LEAGUE] Permanent snapshot[0] loaded from {sp}", flush=True)
                else:
                    extra_init_actors.append(s_actor)
                    print(f"[M4_LEAGUE] Seeded snapshot[{si_idx}] loaded from {sp}", flush=True)

        league = (
            LeagueLitePool(
                num_envs=cfg.num_envs,
                initial_actor=league_init_actor,
                device=device,
                frozen_envs=args.league_frozen_envs,
                self_envs=args.league_self_envs,
                rulebot_envs=args.league_rulebot_envs,
                snapshot_wr_gate=args.league_snapshot_wr_gate,
            )
            if args.league_lite
            else None
        )
        if league is not None and extra_init_actors:
            for ea in extra_init_actors:
                league.add_snapshot(ea)
        if league is not None and relay_extra_snaps:
            for r_sd in relay_extra_snaps:
                r_mod = TankActorNet.from_state_dict(r_sd).to(device)
                r_mod.eval()
                league.add_snapshot(r_mod)
            for ei in range(cfg.num_envs):
                league.env_snap_idx[ei] = ei % len(league.snapshots)
        if league is not None:
            opp_h_max = max([cfg.hidden_dim] + [s.hidden_dim for s in league.snapshots])
            if opp_h_max > opp_h_state.shape[-1]:
                opp_h_state = torch.zeros(
                    (cfg.num_envs, cfg.n_per_team, opp_h_max), dtype=torch.float32, device=device
                )

        t_start = time.perf_counter()
        ep_stuck_pen_acc = np.zeros(cfg.num_envs, dtype=np.float32)
        start_upd = (trainer.update_step + 1) if resumed_from_relay else 1
        for upd in range(start_upd, args.total_updates + 1):
            buf.reset()
            trainer.actor.eval()
            trainer.critic.eval()
            r_stuck_sum = 0.0
            r_stuck_count = 0
            r_stuck_trig_count = 0
            ep_done_count = 0
            ep_cap_hit_count = 0

            for _ in range(cfg.rollout_steps):
                s_vec, ter, a_tok, a_msk, e_tok, e_msk, g_vec, act_msk = slice_team_obs(
                    obs, my_slots
                )

                c_msk = obs["critic_mask"].astype(np.float32)
                c_tok = canonicalize_critic_tokens(obs["critic_tokens"], c_msk, env_teams)
                c_glb = obs["global_vec"][env_idx_1d, my_rep_slot]

                if np.any(env_hflip):
                    for ei in np.nonzero(env_hflip)[0]:
                        fl = apply_horizontal_flip_obs_and_actions(
                            self_vec=s_vec[ei],
                            terrain=ter[ei],
                            ally_tokens=a_tok[ei],
                            enemy_tokens=e_tok[ei],
                            action_masks=act_msk[ei],
                            critic_tokens=c_tok[ei],
                            critic_mask=c_msk[ei],
                        )
                        s_vec[ei] = fl["self_vec"]
                        ter[ei] = fl["terrain"]
                        a_tok[ei] = fl["ally_tokens"]
                        e_tok[ei] = fl["enemy_tokens"]
                        act_msk[ei] = fl["action_masks"]
                        assert fl["critic_tokens"] is not None
                        c_tok[ei] = fl["critic_tokens"]

                h_in_np = h_state.detach().cpu().numpy()

                # Identify neural opponent envs upfront to fuse self-play into main actor
                # forward pass and batch frozen snapshots per unique model (eliminates per-env GPU syncs).
                self_opp_envs: List[int] = []
                frozen_groups: Dict[int, List[int]] = {}
                if league is not None:
                    for ei in range(cfg.num_envs):
                        role = league.roles[ei]
                        if role == "self":
                            self_opp_envs.append(ei)
                        elif role == "frozen":
                            si = int(league.env_snap_idx[ei])
                            frozen_groups.setdefault(si, []).append(ei)

                with torch.inference_mode():
                    b_agents = cfg.num_envs * cfg.n_per_team
                    if self_opp_envs:
                        se_idx = np.asarray(self_opp_envs, dtype=np.int64)
                        se_sub = {k: v[se_idx] for k, v in obs.items()}
                        ss_v, ster, sa_t, sa_m, se_t, se_m, sg_v, sact_m = slice_team_obs(
                            se_sub, opp_slots[se_idx]
                        )
                        n_self_agents = len(self_opp_envs) * cfg.n_per_team
                        b_tot = b_agents + n_self_agents
                        flat_obs = {
                            "self_vec": torch.as_tensor(np.concatenate([s_vec, ss_v], axis=0), device=device).reshape(b_tot, -1),
                            "terrain": torch.as_tensor(np.concatenate([ter, ster], axis=0), device=device).reshape(b_tot, -1),
                            "ally_tokens": torch.as_tensor(np.concatenate([a_tok, sa_t], axis=0), device=device).reshape(b_tot, a_tok.shape[2], a_tok.shape[3]),
                            "ally_mask": torch.as_tensor(np.concatenate([a_msk, sa_m], axis=0), device=device).reshape(b_tot, -1),
                            "enemy_tokens": torch.as_tensor(np.concatenate([e_tok, se_t], axis=0), device=device).reshape(b_tot, e_tok.shape[2], e_tok.shape[3]),
                            "enemy_mask": torch.as_tensor(np.concatenate([e_msk, se_m], axis=0), device=device).reshape(b_tot, -1),
                            "global_vec": torch.as_tensor(np.concatenate([g_vec, sg_v], axis=0), device=device).reshape(b_tot, -1),
                            "action_masks": torch.as_tensor(np.concatenate([act_msk, sact_m], axis=0), device=device).reshape(b_tot, -1),
                        }
                        se_t_idx = torch.as_tensor(se_idx, dtype=torch.long, device=device)
                        h_flat = torch.cat(
                            [h_state.reshape(b_agents, cfg.hidden_dim), opp_h_state.index_select(0, se_t_idx)[..., :cfg.hidden_dim].reshape(n_self_agents, cfg.hidden_dim)],
                            dim=0,
                        )
                        act_all_t, logp_all_t, _, h_all_next = sample_masked_actions(
                            trainer.actor, flat_obs, h_flat, deterministic=False
                        )
                        act_t = act_all_t[:b_agents]
                        logp_t = logp_all_t[:b_agents]
                        h_next = h_all_next[:b_agents]
                        self_opp_act_np = act_all_t[b_agents:].cpu().numpy().reshape(len(self_opp_envs), cfg.n_per_team, 4).astype(np.uint8)
                        opp_h_state[se_t_idx, :, :cfg.hidden_dim] = h_all_next[b_agents:].reshape(len(self_opp_envs), cfg.n_per_team, cfg.hidden_dim).clone()
                    else:
                        flat_obs = {
                            "self_vec": torch.as_tensor(s_vec, device=device).reshape(b_agents, -1),
                            "terrain": torch.as_tensor(ter, device=device).reshape(b_agents, -1),
                            "ally_tokens": torch.as_tensor(a_tok, device=device).reshape(
                                b_agents, a_tok.shape[2], a_tok.shape[3]
                            ),
                            "ally_mask": torch.as_tensor(a_msk, device=device).reshape(b_agents, -1),
                            "enemy_tokens": torch.as_tensor(e_tok, device=device).reshape(
                                b_agents, e_tok.shape[2], e_tok.shape[3]
                            ),
                            "enemy_mask": torch.as_tensor(e_msk, device=device).reshape(b_agents, -1),
                            "global_vec": torch.as_tensor(g_vec, device=device).reshape(b_agents, -1),
                            "action_masks": torch.as_tensor(act_msk, device=device).reshape(
                                b_agents, -1
                            ),
                        }
                        h_flat = h_state.reshape(b_agents, cfg.hidden_dim)
                        act_t, logp_t, _, h_next = sample_masked_actions(
                            trainer.actor, flat_obs, h_flat, deterministic=False
                        )
                        self_opp_act_np = None

                    val_t = trainer.predict_value(
                        torch.as_tensor(c_tok, device=device),
                        torch.as_tensor(c_msk, device=device),
                        torch.as_tensor(c_glb, device=device),
                    )

                    frozen_opp_acts: Dict[int, np.ndarray] = {}
                    if frozen_groups and league is not None:
                        for si, e_list in frozen_groups.items():
                            fe_idx = np.asarray(e_list, dtype=np.int64)
                            fe_sub = {k: v[fe_idx] for k, v in obs.items()}
                            fs_v, fter, fa_t, fa_m, fe_t, fe_m, fg_v, fact_m = slice_team_obs(
                                fe_sub, opp_slots[fe_idx]
                            )
                            bf = len(e_list) * cfg.n_per_team
                            f_obs = {
                                "self_vec": torch.as_tensor(fs_v, device=device).reshape(bf, -1),
                                "terrain": torch.as_tensor(fter, device=device).reshape(bf, -1),
                                "ally_tokens": torch.as_tensor(fa_t, device=device).reshape(bf, fa_t.shape[2], fa_t.shape[3]),
                                "ally_mask": torch.as_tensor(fa_m, device=device).reshape(bf, -1),
                                "enemy_tokens": torch.as_tensor(fe_t, device=device).reshape(bf, fe_t.shape[2], fe_t.shape[3]),
                                "enemy_mask": torch.as_tensor(fe_m, device=device).reshape(bf, -1),
                                "global_vec": torch.as_tensor(fg_v, device=device).reshape(bf, -1),
                                "action_masks": torch.as_tensor(fact_m, device=device).reshape(bf, -1),
                            }
                            fe_t_idx = torch.as_tensor(fe_idx, dtype=torch.long, device=device)
                            snap_h = league.snapshots[si].hidden_dim
                            f_h_in = opp_h_state.index_select(0, fe_t_idx)[..., :snap_h].reshape(bf, snap_h)
                            f_act_t, _, _, f_h_next = sample_masked_actions(
                                league.snapshots[si], f_obs, f_h_in, deterministic=False
                            )
                            opp_h_state[fe_t_idx, :, :snap_h] = f_h_next.reshape(len(e_list), cfg.n_per_team, snap_h).clone()
                            f_act_np = f_act_t.cpu().numpy().reshape(len(e_list), cfg.n_per_team, 4).astype(np.uint8)
                            for pos, ei in enumerate(e_list):
                                frozen_opp_acts[ei] = f_act_np[pos]

                act_np = act_t.cpu().numpy().reshape(cfg.num_envs, cfg.n_per_team, 4)
                logp_np = logp_t.cpu().numpy().reshape(cfg.num_envs, cfg.n_per_team)
                val_np = val_t.cpu().numpy()
                h_state = h_next.reshape(cfg.num_envs, cfg.n_per_team, cfg.hidden_dim).clone()

                # Assemble full actions (RuleBot for rulebot envs, pre-batched neural acts for self/frozen)
                env_act_np = act_np.astype(np.uint8)
                if np.any(env_hflip):
                    for ei in np.nonzero(env_hflip)[0]:
                        env_act_np[ei] = apply_horizontal_flip_actions(env_act_np[ei])

                full_actions = np.zeros((cfg.num_envs, max_tanks, 4), dtype=np.uint8)
                if league is not None:
                    self_pos = {ei: idx for idx, ei in enumerate(self_opp_envs)}
                    for ei, env in enumerate(vec.envs):
                        role = league.roles[ei]
                        if role == "rulebot":
                            full_actions[ei] = env.rule_bot_actions(
                                personality_mode=env_personalities[ei]
                            )
                        elif role == "self":
                            assert self_opp_act_np is not None
                            full_actions[ei, opp_slots[ei]] = self_opp_act_np[self_pos[ei]]
                        else:
                            full_actions[ei, opp_slots[ei]] = frozen_opp_acts[ei]
                        full_actions[ei, my_slots[ei]] = env_act_np[ei]
                else:
                    for ei, env in enumerate(vec.envs):
                        rb = env.rule_bot_actions(personality_mode=env_personalities[ei])
                        full_actions[ei] = rb
                        full_actions[ei, my_slots[ei]] = env_act_np[ei]

                next_obs, rew, dones, infos = vec.step(full_actions, ticks_per_step=6)

                # Training-only timeout draw penalty (official gauntlet eval draw remains 0.0)
                r_win_train = rew["r_win"][env_idx_1d, my_rep_slot].copy()
                if cfg.draw_penalty != 0.0:
                    for ei in range(cfg.num_envs):
                        if dones[ei] and infos[ei]["done"] == 2 and infos[ei]["winner"] == 2:
                            r_win_train[ei] -= cfg.draw_penalty

                # v3.6: Training-only active-stuck penalty (skip full obs slicing when disabled)
                if args.stuck_penalty_weight > 0.0:
                    next_s_vec = next_obs["self_vec"][env_idx_1d[:, None], my_slots]
                    r_stuck, cap_hit = compute_active_stuck_penalty(
                        next_self_vec=next_s_vec,
                        move_dirs=act_np[:, :, 0],
                        ep_acc=ep_stuck_pen_acc,
                        weight=args.stuck_penalty_weight,
                        cap=args.stuck_penalty_cap,
                    )
                else:
                    r_stuck = np.zeros(cfg.num_envs, dtype=np.float32)
                    cap_hit = np.zeros(cfg.num_envs, dtype=bool)
                r_stuck_sum += float(np.sum(r_stuck))
                r_stuck_count += int(r_stuck.size)
                r_stuck_trig_count += int(np.sum(r_stuck < 0.0))

                buf.add(
                    self_vec=s_vec,
                    terrain=ter,
                    ally_tokens=a_tok,
                    ally_mask=a_msk,
                    enemy_tokens=e_tok,
                    enemy_mask=e_msk,
                    global_vec=g_vec,
                    action_masks=act_msk,
                    h_in=h_in_np,
                    critic_tokens=c_tok,
                    critic_mask=c_msk,
                    critic_global=c_glb,
                    actions=act_np,
                    logp=logp_np,
                    r_win=r_win_train,
                    r_hp=rew["r_hp"][env_idx_1d, my_rep_slot],
                    r_ff=rew["r_ff"][env_idx_1d, my_rep_slot],
                    values=val_np,
                    dones=dones.astype(np.float32),
                )
                if args.stuck_penalty_weight > 0.0:
                    buf.rewards[buf.ptr - 1] += r_stuck

                # Auto-reset finished envs with heterogeneous rotation + procedural/hflip sampling
                for ei in range(cfg.num_envs):
                    if dones[ei]:
                        ep_done_count += 1
                        if cap_hit[ei]:
                            ep_cap_hit_count += 1
                        ep_stuck_pen_acc[ei] = 0.0
                        h_state[ei].zero_()
                        opp_h_state[ei].zero_()
                        env_hflip[ei] = bool(rng.random() < hflip_prob)
                        if league is not None and league.roles[ei] == "frozen":
                            won_pool = int(infos[ei].get("winner", -1)) == int(env_teams[ei])
                            league.record_pool_episode(won=won_pool, snap_idx=league.env_snap_idx[ei])
                            league.env_snap_idx[ei] = league.sample_snapshot_idx(rng)
                        is_rulebot_env = (league is None) or (league.roles[ei] == "rulebot")
                        if pfsp is not None and is_rulebot_env:
                            won = int(infos[ei].get("winner", -1)) == int(env_teams[ei])
                            pfsp.record_episode(env_personalities[ei], won=won)
                            rb_indices = [
                                idx for idx in range(cfg.num_envs)
                                if (league is None) or (league.roles[idx] == "rulebot")
                            ]
                            rb_personalities = [env_personalities[idx] for idx in rb_indices]
                            rb_local_pos = rb_indices.index(ei)
                            env_personalities[ei] = pfsp.sample_next(rb_personalities, rb_local_pos, rng)
                        elif is_rulebot_env:
                            env_personalities[ei] = int(rng.integers(1, 5))
                        comp_mode = HET_2V2_COMPS[int(rng.integers(0, len(HET_2V2_COMPS)))][0]
                        new_seed = int(rng.integers(1, 2**31 - 1))
                        next_map_id = (
                            3
                            if (procedural_map_prob > 0.0 and float(rng.random()) < procedural_map_prob)
                            else int(rng.integers(0, 3))
                        )
                        reset_ob, _ = vec.envs[ei].reset(
                            seed=new_seed,
                            map_id=next_map_id,
                            comp_mode=comp_mode,
                            n_per_team=cfg.n_per_team,
                            phase_id=2.0,
                            ff_weight=cfg.ff_weight,
                            opponent=f"rule_bot_{env_personalities[ei]}",
                        )
                        for k in next_obs:
                            next_obs[k][ei] = reset_ob[k]
                obs = next_obs

            with torch.no_grad():
                last_c_msk = obs["critic_mask"].astype(np.float32)
                last_c_tok = canonicalize_critic_tokens(
                    obs["critic_tokens"], last_c_msk, env_teams
                )
                if np.any(env_hflip):
                    for ei in np.nonzero(env_hflip)[0]:
                        valid = last_c_msk[ei] > 0.5
                        last_c_tok[ei, valid, 0] = 1.0 - last_c_tok[ei, valid, 0]
                        last_c_tok[ei, valid, 2] = -last_c_tok[ei, valid, 2]
                        last_c_tok[ei, valid, 4] = -last_c_tok[ei, valid, 4]
                last_val = (
                    trainer.predict_value(
                        torch.as_tensor(last_c_tok, device=device),
                        torch.as_tensor(last_c_msk, dtype=torch.float32, device=device),
                        torch.as_tensor(
                            obs["global_vec"][env_idx_1d, my_rep_slot], device=device
                        ),
                    )
                    .cpu()
                    .numpy()
                )
            buf.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)

            trainer.actor.train()
            trainer.critic.train()
            stats = trainer.update(buf, progress_frac=upd / max(1, args.total_updates))
            last_stats = stats
            elapsed = time.perf_counter() - t_start
            total_env_steps = upd * cfg.num_envs * cfg.rollout_steps
            env_steps_per_s = total_env_steps / max(elapsed, 1e-6)
            r_stk_mean = r_stuck_sum / max(1, r_stuck_count)
            stk_trig_rate = r_stuck_trig_count / max(1, r_stuck_count)
            stk_cap_rate = ep_cap_hit_count / max(1, ep_done_count)
            pfsp_str = f" pfsp_wr={pfsp.format_wr()}" if pfsp is not None else ""
            ap_str = (
                f" lr={stats['actor_lr']:.2e} ec={stats['entropy_coef']:.5f} es={int(stats['early_stopped'])}"
                if cfg.auto_pilot
                else ""
            )
            print(
                f"M4_UPDATE step={int(stats['update_step'])} frozen={int(stats['actor_frozen'])} "
                f"pg={stats['policy_loss']:.4f} vf={stats['value_loss']:.4f} "
                f"ev={stats['explained_variance']:.3f} kl={stats['approx_kl']:.4f} "
                f"cf={stats['clip_frac']:.3f} vfcf={stats['vf_clip_frac']:.3f} "
                f"agn={stats['actor_grad_norm']:.3f} cgn={stats['critic_grad_norm']:.3f} "
                f"klbc={stats['kl_bc']:.4f}({stats['kl_bc_coef']:.3f}) "
                f"ent={stats['entropy']:.3f} r_win={stats['r_win_mean']:.4f} "
                f"r_hp={stats['r_hp_mean']:.4f} r_ff={stats['r_ff_mean']:.4f} "
                f"r_stk={r_stk_mean:.5f} stk_trig={stk_trig_rate:.4f} stk_cap={stk_cap_rate:.3f}{pfsp_str}{ap_str} "
                f"env_steps_s={env_steps_per_s:.1f} elapsed_s={elapsed:.1f}",
                flush=True,
            )

            if args.autosave_every > 0 and upd % args.autosave_every == 0:
                autosave_path = Path(args.registry_dir) / "latest_autosave.pt"
                autosave_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(trainer.state_dict(), str(autosave_path))

            if upd % args.eval_every == 0 or upd == args.total_updates:
                metrics_u, audit_u, gate_u, manifest_u = run_and_register_gauntlet(
                    int(stats["update_step"]),
                    trainer,
                    cfg,
                    device,
                    registry,
                    sim_commit,
                    args,
                    trajectory_rows,
                    last_stats,
                )
                rec_u: Dict[str, Any] = {
                    "step": int(stats["update_step"]),
                    "ckpt_id": manifest_u.parent.name,
                    "weights_path": str(manifest_u.parent / "checkpoint.pt"),
                    "agg_wr": float(metrics_u["aggregate_win_rate"]),
                    "worst_p": float(gate_u["worst_personality_win_rate"]),
                    "mirror_draw": 0.0,
                    "vs_u200_wr": 0.0,
                    "vs_u200_draw": 0.0,
                }
                if league is not None:
                    added_snap, pool_wr = league.maybe_add_snapshot(trainer.actor, promoted=bool(gate_u.get('promoted', False)))
                    from training.eval_gauntlet import _run_batched_matches
                    l_specs = [
                        {
                            "seed": lseed,
                            "map_id": si % 3,
                            "comp_mode": HET_2V2_COMPS[si % len(HET_2V2_COMPS)][0],
                            "actor_team": side,
                            "opponent_personality": 1,
                            "p_name": "Neural",
                        }
                        for si, lseed in enumerate((9101, 9102, 9103, 9104))
                        for side in (0, 1)
                    ]
                    l_vec = TankVexVecEnv(num_envs=len(l_specs))
                    try:
                        m_res = _run_batched_matches(
                            l_vec,
                            trainer.actor,
                            device,
                            l_specs,
                            n_per_team=cfg.n_per_team,
                            opponent_actor=trainer.actor,
                            deterministic=True,
                            phase_id=float(args.eval_phase_id),
                            ff_weight=float(args.eval_ff_weight),
                        )
                        v_res = _run_batched_matches(
                            l_vec,
                            trainer.actor,
                            device,
                            l_specs,
                            n_per_team=cfg.n_per_team,
                            opponent_actor=league.snapshots[0],
                            deterministic=True,
                            phase_id=float(args.eval_phase_id),
                            ff_weight=float(args.eval_ff_weight),
                        )
                    finally:
                        l_vec.close()
                    m_draw = sum(1 for r in m_res if r.get("winner") == 2) / len(m_res)
                    m_shots = sum(r.get("actual_shots_fired", 0) for r in m_res)
                    v_wr = sum(1 for r in v_res if r.get("winner") == r.get("actor_team")) / len(v_res)
                    v_draw = sum(1 for r in v_res if r.get("winner") == 2) / len(v_res)
                    v_shots = sum(r.get("actual_shots_fired", 0) for r in v_res)
                    print(
                        f"M4_LEAGUE_EVAL step={int(stats['update_step'])} pool_size={len(league.snapshots)} "
                        f"pool_wr={pool_wr:.3f} added_snap={int(added_snap)} "
                        f"mirror_draw={m_draw:.3f} mirror_shots={m_shots} "
                        f"vs_u200_wr={v_wr:.3f} vs_u200_draw={v_draw:.3f} vs_u200_shots={v_shots}",
                        flush=True,
                    )
                    rec_u["mirror_draw"] = float(m_draw)
                    rec_u["vs_u200_wr"] = float(v_wr)
                    rec_u["vs_u200_draw"] = float(v_draw)
                screen_records.append(rec_u)
                if cfg.auto_pilot and int(stats["update_step"]) > cfg.critic_warmup_updates:
                    eval_wr = float(metrics_u["aggregate_win_rate"])
                    eval_worst_p = float(gate_u["worst_personality_win_rate"])
                    eval_stk = float(audit_u.get("stuck_rate", 0.0))
                    if league is not None:
                        eval_m_draw = float(rec_u["mirror_draw"])
                        eval_vs_u200 = float(rec_u["vs_u200_wr"])
                        # 3-Gate Composite Health Score (Gate 1 RuleBot + Gate 2 Mirror + Gate 3 Champion)
                        gate_score = (
                            0.40 * eval_wr
                            + 0.25 * eval_worst_p
                            + 0.15 * (1.0 - eval_m_draw)
                            + 0.20 * eval_vs_u200
                        )
                        # Kompas 3-Gate: shift league env focus toward the weakest active gate
                        compass_focus = "balanced"
                        if eval_wr < 0.75 or eval_worst_p < 0.45:
                            compass_focus = "rulebot"
                        elif eval_m_draw > 0.20:
                            compass_focus = "self"
                        elif eval_vs_u200 < 0.55:
                            compass_focus = "frozen"
                        if compass_focus != "balanced":
                            fc, sc, rc_n = league.rebalance_roles(compass_focus, delta=2, min_per_role=2)
                        else:
                            fc, sc, rc_n = league.role_counts()
                        print(
                            f"M4_AUTOPILOT_COMPASS step={int(stats['update_step'])} "
                            f"gate_score={gate_score:.3f} focus={compass_focus} "
                            f"roles=F:{fc}/S:{sc}/R:{rc_n}",
                            flush=True,
                        )
                    else:
                        gate_score = eval_wr

                    if ap_cooldown > 0:
                        ap_cooldown -= 1
                    catastrophic = (
                        ap_best_anchor_state is not None
                        and (
                            gate_score < (ap_best_anchor_wr - float(args.auto_rollback_drop))
                            or eval_stk > float(args.auto_rollback_stk)
                        )
                    )
                    if catastrophic:
                        ap_strikes += 1
                        print(
                            f"M4_AUTOPILOT_STRIKE step={int(stats['update_step'])} "
                            f"strikes={ap_strikes}/2 score={gate_score:.3f} anchor={ap_best_anchor_wr:.3f} "
                            f"stk={eval_stk:.3f} cooldown={ap_cooldown}",
                            flush=True,
                        )
                        if (
                            ap_strikes >= 2
                            and ap_cooldown == 0
                            and ap_rollbacks_used < int(args.auto_rollback_max)
                        ):
                            trainer.load_state_dict(ap_best_anchor_state)
                            trainer.current_actor_lr = max(
                                cfg.auto_lr_min, trainer.current_actor_lr * 0.5
                            )
                            trainer.current_critic_lr = float(
                                np.clip(
                                    trainer.current_actor_lr * cfg.auto_critic_lr_ratio,
                                    1e-4,
                                    1e-3,
                                )
                            )
                            trainer._set_actor_lr(trainer.current_actor_lr)
                            trainer._set_critic_lr(trainer.current_critic_lr)
                            ap_strikes = 0
                            ap_cooldown = 2
                            ap_rollbacks_used += 1
                            print(
                                f"M4_AUTOPILOT_ROLLBACK step={int(stats['update_step'])} "
                                f"restored_anchor={ap_best_anchor_wr:.3f} "
                                f"new_lr={trainer.current_actor_lr:.2e} "
                                f"rollbacks_used={ap_rollbacks_used}/{int(args.auto_rollback_max)}",
                                flush=True,
                            )
                    else:
                        ap_strikes = 0
                        if gate_score >= ap_best_anchor_wr and eval_stk <= 0.05:
                            ap_best_anchor_wr = gate_score
                            ap_best_anchor_state = _clone_state_cpu(trainer.state_dict())
                if relay_latest_path is not None:
                    _save_relay_atomic(league)
                if args.fail_fast_gates and upd < args.total_updates:
                    prune_reason = check_midrun_pruner_gate(audit_u, last_stats)
                    if prune_reason is not None:
                        print(
                            f"M4_FAIL_FAST_ABORT stage=u{int(stats['update_step']):05d} "
                            f"reason={prune_reason}",
                            flush=True,
                        )
                        _print_trajectory_summary(trajectory_rows)
                        sys.exit(2)

            if args.max_wall_minutes > 0.0 and (time.perf_counter() - t_start) >= float(args.max_wall_minutes) * 60.0:
                if relay_latest_path is not None:
                    _save_relay_atomic(league)
                print(
                    f"M4_RELAY_WALL_STOP step={int(stats['update_step'])} "
                    f"elapsed_m={(time.perf_counter() - t_start)/60.0:.2f} "
                    f"limit_m={float(args.max_wall_minutes):.2f}",
                    flush=True,
                )
                break

        if relay_latest_path is not None and last_stats is not None:
            _save_relay_atomic(league)
        _print_trajectory_summary(trajectory_rows)
        if int(args.post_screen_top_k) > 0 and screen_records:
            top_cands = rank_screen_candidates(
                screen_records,
                warmup_updates=cfg.critic_warmup_updates,
                top_k=int(args.post_screen_top_k),
            )
            opp_anchor = league.snapshots[0] if (league is not None and league.snapshots) else None
            best_rec: Optional[Dict[str, Any]] = None
            best_tuple = (-1e9, -1e9, -1e9)
            for rec in top_cands:
                w_path = Path(rec["weights_path"])
                if not w_path.is_file():
                    print(f"SCREEN_2SIDE_SKIP missing={w_path}", flush=True)
                    continue
                sd = torch.load(str(w_path), map_location=device, weights_only=False)
                cand_actor = TankActorNet.from_state_dict(sd["actor"] if "actor" in sd else sd).to(device)
                t_s = time.perf_counter()
                m_sc = run_batched_two_sided_screen(
                    cand_actor,
                    None,
                    device,
                    n_per_team=cfg.n_per_team,
                    phase_id=float(args.eval_phase_id),
                    ff_weight=float(args.eval_ff_weight),
                )
                print(
                    f"SCREEN_2SIDE {rec['ckpt_id']} MIRROR {m_sc['wins']}W-{m_sc['losses']}L-{m_sc['draws']}D "
                    f"avg_dur={m_sc['avg_dur_s']:.1f}s shots={m_sc['shots_per_g']:.1f} "
                    f"kills={m_sc['kills_per_g']:.1f} ff={m_sc['ff_per_g']:.1f} ({time.perf_counter() - t_s:.1f}s)",
                    flush=True,
                )
                v_wr = 0.0
                v_dr = 0.0
                if opp_anchor is not None:
                    t_v = time.perf_counter()
                    v_sc = run_batched_two_sided_screen(
                        cand_actor,
                        opp_anchor,
                        device,
                        n_per_team=cfg.n_per_team,
                        phase_id=float(args.eval_phase_id),
                        ff_weight=float(args.eval_ff_weight),
                    )
                    v_wr = float(v_sc["wr"])
                    v_dr = float(v_sc["draw_rate"])
                    print(
                        f"SCREEN_2SIDE {rec['ckpt_id']} VS_U200 {v_sc['wins']}W-{v_sc['losses']}L-{v_sc['draws']}D "
                        f"avg_dur={v_sc['avg_dur_s']:.1f}s shots={v_sc['shots_per_g']:.1f} "
                        f"kills={v_sc['kills_per_g']:.1f} ff={v_sc['ff_per_g']:.1f} ({time.perf_counter() - t_v:.1f}s)",
                        flush=True,
                    )
                rank_key = (
                    float(rec["agg_wr"]) + 0.5 * float(rec["worst_p"]) + v_wr - float(m_sc["draw_rate"]) - 0.5 * v_dr,
                    v_wr,
                    -float(m_sc["draw_rate"]),
                )
                if rank_key > best_tuple:
                    best_tuple = rank_key
                    best_rec = rec
            if best_rec is not None:
                best_out = (
                    Path(args.post_screen_best_out)
                    if args.post_screen_best_out
                    else Path(args.registry_dir) / "best_screened.pt"
                )
                best_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_rec["weights_path"], str(best_out))
                print(
                    f"POST_SCREEN_BEST ckpt={best_rec['ckpt_id']} src={best_rec['weights_path']} dst={best_out}",
                    flush=True,
                )
    finally:
        vec.close()



def rank_screen_candidates(
    records: List[Dict[str, Any]],
    warmup_updates: int,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Rank registered checkpoints using in-loop gauntlet + league metrics."""
    if not records or top_k <= 0:
        return []
    post_warmup = [r for r in records if int(r.get("step", 0)) > int(warmup_updates)]
    pool = post_warmup if post_warmup else list(records)

    def _score(r: Dict[str, Any]) -> float:
        return (
            float(r.get("agg_wr", 0.0))
            + 0.5 * float(r.get("worst_p", 0.0))
            + 0.8 * float(r.get("vs_u200_wr", 0.0))
            - 0.8 * float(r.get("mirror_draw", 0.0))
            - 0.5 * float(r.get("vs_u200_draw", 0.0))
        )

    ranked = sorted(pool, key=_score, reverse=True)
    return ranked[: int(top_k)]


def run_batched_two_sided_screen(
    actor: TankActorNet,
    opp_actor: Optional[TankActorNet],
    device: torch.device,
    n_per_team: int = 10,
    seeds: Tuple[int, ...] = (9201, 9202, 9203, 9204),
    phase_id: float = 2.0,
    ff_weight: float = 1.0,
) -> Dict[str, Any]:
    """Run mirrored 2-sided batched evaluation (len(seeds)*2 envs in one batch) with full combat counters."""
    actor.eval()
    opp = actor if opp_actor is None else opp_actor
    opp.eval()
    specs = [
        {
            "seed": int(sd),
            "map_id": si % 3,
            "comp_mode": HET_2V2_COMPS[si % len(HET_2V2_COMPS)][0],
            "actor_team": side,
        }
        for si, sd in enumerate(seeds)
        for side in (0, 1)
    ]
    n_envs = len(specs)
    vec = TankVexVecEnv(num_envs=n_envs)
    try:
        obs_list = []
        for ei, sp in enumerate(specs):
            o, _ = vec.envs[ei].reset(
                seed=sp["seed"],
                map_id=sp["map_id"],
                comp_mode=sp["comp_mode"],
                n_per_team=n_per_team,
                phase_id=float(phase_id),
                ff_weight=float(ff_weight),
                opponent="self_play",
            )
            obs_list.append(o)
        obs = {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0]}

        slots_t0 = np.arange(0, 2 * n_per_team, 2, dtype=np.int64)
        slots_t1 = np.arange(1, 2 * n_per_team, 2, dtype=np.int64)
        actor_slots = np.stack(
            [slots_t0 if sp["actor_team"] == 0 else slots_t1 for sp in specs], axis=0
        )
        opp_slots = np.stack(
            [slots_t1 if sp["actor_team"] == 0 else slots_t0 for sp in specs], axis=0
        )

        h_dim = int(actor.hidden_dim)
        h_a = torch.zeros((n_envs, n_per_team, h_dim), dtype=torch.float32, device=device)
        h_o = torch.zeros((n_envs, n_per_team, int(opp.hidden_dim)), dtype=torch.float32, device=device)
        done_mask = np.zeros(n_envs, dtype=bool)
        results: List[Optional[Dict[str, Any]]] = [None] * n_envs
        ep_shots = np.zeros(n_envs, dtype=np.int64)
        ep_kills = np.zeros(n_envs, dtype=np.int64)
        ep_ff = np.zeros(n_envs, dtype=np.int64)
        is_mirror = opp_actor is None

        while not bool(done_mask.all()):
            active = np.flatnonzero(~done_mask)
            n_act = len(active)
            sub_obs = {k: v[active] for k, v in obs.items()}
            b_a = n_act * n_per_team

            def _infer(net: TankActorNet, sl: np.ndarray, h_in: torch.Tensor):
                sv, ter, at, am, et, em, gv, actm = slice_team_obs(sub_obs, sl)
                with torch.inference_mode():
                    a_t, _, _, h_next = sample_masked_actions(
                        net,
                        {
                            "self_vec": torch.as_tensor(sv, device=device).reshape(b_a, -1),
                            "terrain": torch.as_tensor(ter, device=device).reshape(b_a, -1),
                            "ally_tokens": torch.as_tensor(at, device=device).reshape(b_a, at.shape[2], at.shape[3]),
                            "ally_mask": torch.as_tensor(am, device=device).reshape(b_a, -1),
                            "enemy_tokens": torch.as_tensor(et, device=device).reshape(b_a, et.shape[2], et.shape[3]),
                            "enemy_mask": torch.as_tensor(em, device=device).reshape(b_a, -1),
                            "global_vec": torch.as_tensor(gv, device=device).reshape(b_a, -1),
                            "action_masks": torch.as_tensor(actm, device=device).reshape(b_a, -1),
                        },
                        h_in.reshape(b_a, int(net.hidden_dim)),
                        deterministic=True,
                    )
                return (
                    a_t.cpu().numpy().reshape(n_act, n_per_team, 4).astype(np.uint8),
                    h_next.reshape(n_act, n_per_team, int(net.hidden_dim)).clone(),
                )

            if is_mirror:
                # Fuse both teams into a single forward pass (halves GPU kernel launches)
                sv1, ter1, at1, am1, et1, em1, gv1, actm1 = slice_team_obs(sub_obs, actor_slots[active])
                sv2, ter2, at2, am2, et2, em2, gv2, actm2 = slice_team_obs(sub_obs, opp_slots[active])
                b_both = 2 * b_a
                with torch.inference_mode():
                    a_both, _, _, h_both = sample_masked_actions(
                        actor,
                        {
                            "self_vec": torch.as_tensor(np.concatenate([sv1, sv2], axis=0), device=device).reshape(b_both, -1),
                            "terrain": torch.as_tensor(np.concatenate([ter1, ter2], axis=0), device=device).reshape(b_both, -1),
                            "ally_tokens": torch.as_tensor(np.concatenate([at1, at2], axis=0), device=device).reshape(b_both, at1.shape[2], at1.shape[3]),
                            "ally_mask": torch.as_tensor(np.concatenate([am1, am2], axis=0), device=device).reshape(b_both, -1),
                            "enemy_tokens": torch.as_tensor(np.concatenate([et1, et2], axis=0), device=device).reshape(b_both, et1.shape[2], et1.shape[3]),
                            "enemy_mask": torch.as_tensor(np.concatenate([em1, em2], axis=0), device=device).reshape(b_both, -1),
                            "global_vec": torch.as_tensor(np.concatenate([gv1, gv2], axis=0), device=device).reshape(b_both, -1),
                            "action_masks": torch.as_tensor(np.concatenate([actm1, actm2], axis=0), device=device).reshape(b_both, -1),
                        },
                        torch.cat([h_a[active].reshape(b_a, h_dim), h_o[active].reshape(b_a, h_dim)], dim=0),
                        deterministic=True,
                    )
                a_both_np = a_both.cpu().numpy().reshape(2 * n_act, n_per_team, 4).astype(np.uint8)
                act_a = a_both_np[:n_act]
                act_o = a_both_np[n_act:]
                h_a[active] = h_both[:b_a].reshape(n_act, n_per_team, h_dim).clone()
                h_o[active] = h_both[b_a:].reshape(n_act, n_per_team, h_dim).clone()
            else:
                act_a, h_a_next = _infer(actor, actor_slots[active], h_a[active])
                act_o, h_o_next = _infer(opp, opp_slots[active], h_o[active])
                h_a[active] = h_a_next
                h_o[active] = h_o_next

            next_obs_list = list(obs_list)
            for idx, ei in enumerate(active):
                prev_ammo = obs_list[ei]["self_vec"][: 2 * n_per_team, 9].copy()
                prev_alive = (
                    (obs_list[ei]["self_vec"][: 2 * n_per_team, 11] > 0.5)
                    & (obs_list[ei]["self_vec"][: 2 * n_per_team, 12] < 0.5)
                )
                full_act = np.zeros((int(vec.envs[ei].layout.max_tanks), 4), dtype=np.uint8)
                full_act[actor_slots[ei]] = act_a[idx]
                full_act[opp_slots[ei]] = act_o[idx]
                no, _, d, info = vec.envs[ei].step(full_act, ticks_per_step=6)
                next_obs_list[ei] = no
                cur_ammo = no["self_vec"][: 2 * n_per_team, 9]
                ep_shots[ei] += int(np.sum(prev_alive & ((prev_ammo - cur_ammo) > 1e-6)))
                if d:
                    done_mask[ei] = True
                    ev = vec.envs[ei].get_event_counts()
                    results[ei] = {
                        "winner": int(info.get("winner", 2)),
                        "actor_team": int(specs[ei]["actor_team"]),
                        "ticks": int(info.get("tick", 0)),
                        "shots": int(ep_shots[ei]),
                        "kills": int(ev.get("tank_destroyed", 0)),
                        "ff": int(ev.get("friendly_fire", 0)),
                    }
            obs_list = next_obs_list
            obs = {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0]}
    finally:
        vec.close()

    fin = [r for r in results if r is not None]
    n_g = max(1, len(fin))
    wins = sum(1 for r in fin if r["winner"] == r["actor_team"])
    draws = sum(1 for r in fin if r["winner"] == 2)
    losses = len(fin) - wins - draws
    return {
        "games": len(fin),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "wr": wins / n_g,
        "draw_rate": draws / n_g,
        "avg_dur_s": sum(r["ticks"] / 30.0 for r in fin) / n_g,
        "shots_per_g": sum(r["shots"] for r in fin) / n_g,
        "kills_per_g": sum(r["kills"] for r in fin) / n_g,
        "ff_per_g": sum(r["ff"] for r in fin) / n_g,
    }

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TankVex M4 CTDE MAPPO Kaggle T4 Runner (v3)")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--n-per-team", type=int, default=2)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--value-clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=6)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--entropy-start", type=float, default=0.01)
    p.add_argument("--entropy-end", type=float, default=0.003)
    p.add_argument("--ff-weight", type=float, default=1.0)
    p.add_argument("--draw-penalty", type=float, default=0.30)
    p.add_argument("--bc-steps", type=int, default=1536)
    p.add_argument("--bc-epochs", type=int, default=15)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--bc-seed", type=int, default=7001)
    p.add_argument("--warmup-updates", type=int, default=15)
    p.add_argument("--total-updates", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--autosave-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--registry-dir", type=str, default="checkpoints/m4_registry")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--export-onnx-on-promote", action="store_true")
    # v3 isolated stabilization flags
    p.add_argument("--kl-bc-start", type=float, default=0.0)
    p.add_argument("--kl-bc-end", type=float, default=0.0)
    p.add_argument("--kl-bc-decay-end-update", type=int, default=120)
    p.add_argument("--critic-ortho-init", action="store_true")
    p.add_argument("--grad-accum-full-batch", action="store_true")
    p.add_argument("--no-adv-norm", action="store_true")
    # v2.0 C2 architecture & training upgrade flags (all default to exact v1 contract)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--entity-dim", type=int, default=48)
    p.add_argument("--use-cross-attn", action="store_true")
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--entity-layer-norm", action="store_true")
    p.add_argument("--critic-entity-dim", type=int, default=64)
    p.add_argument("--critic-hidden-dim", type=int, default=128)
    p.add_argument("--critic-use-attn", action="store_true")
    p.add_argument("--bptt-chunk-len", type=int, default=0)
    p.add_argument("--fix-value-norm", action="store_true")
    # v3.1 decoupled BC artifact + 3-stage fail-fast gates
    p.add_argument("--bc-only", action="store_true")
    p.add_argument("--save-bc-ckpt", type=str, default=None)
    p.add_argument("--load-bc-ckpt", type=str, default=None)
    p.add_argument("--skip-u00000-eval", action="store_true")
    p.add_argument("--fail-fast-gates", action="store_true")
    # v3.2 BC personality ablation + isolated eval diagnostic controls
    p.add_argument("--bc-personalities", type=str, default="1,2,3,4")
    p.add_argument("--eval-stochastic", action="store_true")
    p.add_argument("--eval-phase-id", type=float, default=2.0)
    p.add_argument("--eval-ff-weight", type=float, default=1.0)
    # v3.3 RuleBot expert floor + BC phase/ff alignment
    p.add_argument("--bc-phase-id", type=float, default=2.0)
    p.add_argument("--bc-ff-weight", type=float, default=1.0)
    p.add_argument("--eval-rulebot-expert", type=str, default=None)
    # v3.6 Python-only active-stuck penalty (averaged over alive controlled agents, capped per episode)
    p.add_argument("--stuck-penalty-weight", type=float, default=0.0)
    p.add_argument("--stuck-penalty-cap", type=float, default=0.0)
    # Stratified PFSP opponent sampling
    p.add_argument("--pfsp", action="store_true")
    p.add_argument("--pfsp-alpha", type=float, default=0.05)
    p.add_argument("--pfsp-power", type=float, default=1.5)
    p.add_argument("--pfsp-eps", type=float, default=0.05)
    p.add_argument("--pfsp-min-envs-per-p", type=int, default=2)
    # League-Lite 10v10 self-play flags (4 frozen + 2 current self + 2 RuleBot anchor)
    p.add_argument("--league-lite", action="store_true")
    p.add_argument("--league-frozen-envs", type=int, default=4)
    p.add_argument("--league-self-envs", type=int, default=2)
    p.add_argument("--league-rulebot-envs", type=int, default=2)
    p.add_argument("--league-snapshot-wr-gate", type=float, default=0.60)
    p.add_argument("--league-init-snapshot", type=str, default=None)
    # Optional post-training batched 2-sided screening (0 = disabled, backward-compatible)
    p.add_argument("--post-screen-top-k", type=int, default=0)
    p.add_argument("--post-screen-best-out", type=str, default=None)
    # v2.1 opt-in Auto-Pilot 4-Layer Guards + Multi-Account Relay flags
    p.add_argument("--auto-pilot", action="store_true")
    p.add_argument("--target-kl-per-head", type=float, default=0.0006)
    p.add_argument("--auto-lr-min", type=float, default=3e-5)
    p.add_argument("--auto-lr-max", type=float, default=2.5e-4)
    p.add_argument("--auto-ent-min", type=float, default=1e-4)
    p.add_argument("--auto-ent-max", type=float, default=0.002)
    p.add_argument("--auto-rollback-max", type=int, default=2)
    p.add_argument("--auto-rollback-drop", type=float, default=0.20)
    p.add_argument("--auto-rollback-stk", type=float, default=0.15)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--relay-dir", type=str, default=None)
    # STEP_16: Horizontal Flip 50% augmentation & Procedural Map (map_id=3) mixing
    p.add_argument("--hflip-prob", type=float, default=0.5)
    p.add_argument("--procedural-map-prob", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    train_m4(parse_args())
