"""TankVex M4 4-Personality RuleBot Mini-Gauntlet Evaluator & Behavior Audit JSON.

Evaluates a fog-safe `TankActorNet` on fixed mirrored seed suites across heterogeneous
2v2 compositions (Light+Heavy, Light+Medium, Medium+Heavy) against all 4 RuleBot
personalities (Brawler, Flanker, Defensive, SniperOverwatch) with Wilson 95% CI and
per-class behavior audit metrics (survival, stuck rate, fire-mask rate, ammo-0 disables).

Vectorized via `TankVexVecEnv` so all mirrored games in a batch share a single GPU
forward pass per decision step while keeping bit-exact match determinism and schema.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.env_ffi import COMP_NAMES, MAP_NAMES, TankVexEnv, TankVexVecEnv
from training.mappo import sample_masked_actions
from training.models import TankActorNet

SEED_SUITE_VERSION = "m4_2v2_het_v1"

PERSONALITIES: Dict[str, int] = {
    "Brawler": 1,
    "Flanker": 2,
    "Defensive": 3,
    "SniperOverwatch": 4,
}

# Heterogeneous 2v2 compositions: (comp_mode, label)
HET_2V2_COMPS: Tuple[Tuple[int, str], ...] = (
    (3, "light_heavy"),
    (1, "light_medium"),
    (2, "medium_heavy"),
)

CLASS_NAMES = ("Light", "Medium", "Heavy", "Artillery")


def wilson_ci95(wins: float, total: int) -> Tuple[float, float]:
    """Computes Wilson score 95% confidence interval [low, high] in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, wins / float(total)))
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _team_tank_indices(n_per_team: int, team: int) -> np.ndarray:
    """In TankVex reset, tanks spawn alternating: Team 0 = even, Team 1 = odd."""
    return np.arange(team, 2 * n_per_team, 2, dtype=np.int64)


def _obs_slice_to_torch(
    obs: Dict[str, np.ndarray], idx: np.ndarray, device: torch.device
) -> Dict[str, torch.Tensor]:
    return {
        "self_vec": torch.as_tensor(obs["self_vec"][idx], device=device),
        "terrain": torch.as_tensor(obs["terrain"][idx], device=device),
        "ally_tokens": torch.as_tensor(obs["ally_tokens"][idx], device=device),
        "ally_mask": torch.as_tensor(obs["ally_mask"][idx], dtype=torch.float32, device=device),
        "enemy_tokens": torch.as_tensor(obs["enemy_tokens"][idx], device=device),
        "enemy_mask": torch.as_tensor(obs["enemy_mask"][idx], dtype=torch.float32, device=device),
        "global_vec": torch.as_tensor(obs["global_vec"][idx], device=device),
        "action_masks": torch.as_tensor(
            obs["action_masks"][idx], dtype=torch.float32, device=device
        ),
    }


def _stack_active_obs_to_torch(
    obs_list: List[Dict[str, np.ndarray]],
    idx_list: List[np.ndarray],
    active_slots: List[int],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Stacks [len(active_slots) * n_per_team, ...] observations into one GPU batch."""
    self_v = np.concatenate([obs_list[i]["self_vec"][idx_list[i]] for i in active_slots], axis=0)
    ter = np.concatenate([obs_list[i]["terrain"][idx_list[i]] for i in active_slots], axis=0)
    a_tok = np.concatenate([obs_list[i]["ally_tokens"][idx_list[i]] for i in active_slots], axis=0)
    a_msk = np.concatenate([obs_list[i]["ally_mask"][idx_list[i]] for i in active_slots], axis=0)
    e_tok = np.concatenate([obs_list[i]["enemy_tokens"][idx_list[i]] for i in active_slots], axis=0)
    e_msk = np.concatenate([obs_list[i]["enemy_mask"][idx_list[i]] for i in active_slots], axis=0)
    g_vec = np.concatenate([obs_list[i]["global_vec"][idx_list[i]] for i in active_slots], axis=0)
    am = np.concatenate([obs_list[i]["action_masks"][idx_list[i]] for i in active_slots], axis=0)
    return {
        "self_vec": torch.as_tensor(self_v, device=device),
        "terrain": torch.as_tensor(ter, device=device),
        "ally_tokens": torch.as_tensor(a_tok, device=device),
        "ally_mask": torch.as_tensor(a_msk, dtype=torch.float32, device=device),
        "enemy_tokens": torch.as_tensor(e_tok, device=device),
        "enemy_mask": torch.as_tensor(e_msk, dtype=torch.float32, device=device),
        "global_vec": torch.as_tensor(g_vec, device=device),
        "action_masks": torch.as_tensor(am, dtype=torch.float32, device=device),
    }


@torch.no_grad()
def run_mirrored_match(
    env: TankVexEnv,
    actor: TankActorNet,
    device: torch.device,
    seed: int,
    map_id: int,
    comp_mode: int,
    n_per_team: int,
    opponent_personality: int,
    actor_team: int,
    opponent_actor: Optional[TankActorNet] = None,
    max_decision_steps: int = 2400,
    deterministic: bool = True,
    phase_id: float = 2.0,
    ff_weight: float = 1.0,
) -> Dict[str, Any]:
    """Runs one match with `actor` on `actor_team` (0 or 1); official default is deterministic/phase2."""
    obs, info = env.reset(
        seed=seed,
        map_id=map_id,
        comp_mode=comp_mode,
        n_per_team=n_per_team,
        phase_id=phase_id,
        ff_weight=ff_weight,
        opponent="champion" if opponent_actor is not None else f"rule_bot_{opponent_personality}",
    )
    my_idx = _team_tank_indices(n_per_team, actor_team)
    opp_idx = _team_tank_indices(n_per_team, 1 - actor_team)

    h_my = torch.zeros((n_per_team, actor.hidden_dim), dtype=torch.float32, device=device)
    h_opp = (
        torch.zeros((n_per_team, opponent_actor.hidden_dim), dtype=torch.float32, device=device)
        if opponent_actor is not None
        else None
    )

    fire_cmd_steps = 0
    fire_legal_steps = 0
    actual_shots_fired = 0
    stuck_steps = 0
    active_stuck_steps = 0
    wall_lt50m_steps = 0
    alive_tank_steps = 0
    disabled_by_ammo_tanks = 0
    class_survival_steps = {c: 0 for c in CLASS_NAMES}
    class_total_steps = {c: 0 for c in CLASS_NAMES}
    wall_norm_thresh = 50.0 / 1500.0
    max_tanks = int(env.layout.max_tanks)

    for _ in range(max_decision_steps):
        if opponent_actor is None:
            actions = env.rule_bot_actions(personality_mode=opponent_personality).copy()
        else:
            actions = np.zeros((max_tanks, 4), dtype=np.uint8)
            opp_t = _obs_slice_to_torch(obs, opp_idx, device)
            opp_act, _, _, h_opp = sample_masked_actions(
                opponent_actor, opp_t, h_opp, deterministic=True
            )
            actions[opp_idx] = opp_act.cpu().numpy().astype(np.uint8)

        my_t = _obs_slice_to_torch(obs, my_idx, device)
        my_act, _, _, h_my = sample_masked_actions(actor, my_t, h_my, deterministic=deterministic)
        my_act_np = my_act.cpu().numpy().astype(np.uint8)
        actions[my_idx] = my_act_np

        prev_ammo = [float(obs["self_vec"][tid, 9]) for tid in my_idx]
        prev_alive = [
            obs["self_vec"][tid, 11] > 0.5 and obs["self_vec"][tid, 12] < 0.5 for tid in my_idx
        ]
        for local_k, tid in enumerate(my_idx):
            sv = obs["self_vec"][tid]
            cls_idx = int(np.argmax(sv[19:23]))
            cls_name = CLASS_NAMES[cls_idx] if cls_idx < 4 else "Light"
            class_total_steps[cls_name] += 1
            if prev_alive[local_k]:
                alive_tank_steps += 1
                class_survival_steps[cls_name] += 1
                ox, oy = float(sv[0]), float(sv[1])
                if min(ox, 1.0 - ox, oy, 1.0 - oy) < wall_norm_thresh:
                    wall_lt50m_steps += 1
                if obs["action_masks"][tid, 25] == 1:
                    fire_legal_steps += 1
                if my_act_np[local_k, 3] == 1:
                    fire_cmd_steps += 1
                if sv[16] > 0.5:
                    stuck_steps += 1
                    if my_act_np[local_k, 0] < 8:
                        active_stuck_steps += 1

        obs, _, done, info = env.step(actions, ticks_per_step=6)
        for local_k, tid in enumerate(my_idx):
            if prev_alive[local_k] and prev_ammo[local_k] - float(obs["self_vec"][tid, 9]) > 1e-6:
                actual_shots_fired += 1
        if done:
            break

    for tid in my_idx:
        sv = obs["self_vec"][tid]
        if sv[12] > 0.5 and sv[9] <= 1e-6:
            disabled_by_ammo_tanks += 1

    winner = int(info["winner"])
    if winner == actor_team:
        score = 1.0
    elif winner == 2:
        score = 0.5
    else:
        score = 0.0

    return {
        "seed": seed,
        "map_id": MAP_NAMES.get(map_id, f"map_{map_id}"),
        "composition": COMP_NAMES.get(comp_mode, f"comp_{comp_mode}"),
        "actor_team": actor_team,
        "winner": winner,
        "score": score,
        "done_code": int(info["done"]),
        "duration_s": float(info["tick"]) / 30.0,
        "state_hash": f"{int(info['state_hash']):#018x}",
        "fire_cmd_steps": fire_cmd_steps,
        "fire_legal_steps": fire_legal_steps,
        "actual_shots_fired": actual_shots_fired,
        "stuck_steps": stuck_steps,
        "active_stuck_steps": active_stuck_steps,
        "wall_lt50m_steps": wall_lt50m_steps,
        "alive_tank_steps": alive_tank_steps,
        "disabled_by_ammo_tanks": disabled_by_ammo_tanks,
        "class_survival_steps": class_survival_steps,
        "class_total_steps": class_total_steps,
    }


@torch.no_grad()
def _run_batched_matches(
    vec: TankVexVecEnv,
    actor: Optional[TankActorNet],
    device: torch.device,
    match_specs: Sequence[Dict[str, Any]],
    n_per_team: int,
    opponent_actor: Optional[TankActorNet] = None,
    max_decision_steps: int = 2400,
    deterministic: bool = True,
    phase_id: float = 2.0,
    ff_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """Runs a chunk of <= vec.num_envs deterministic matches in lockstep batched GPU passes."""
    m = len(match_specs)
    if m == 0:
        return []
    if m > vec.num_envs:
        raise ValueError(f"Chunk size {m} exceeds vec.num_envs={vec.num_envs}")

    obs_list: List[Dict[str, np.ndarray]] = []
    info_list: List[Dict[str, Any]] = []
    my_idx_list: List[np.ndarray] = []
    opp_idx_list: List[np.ndarray] = []

    for i, spec in enumerate(match_specs):
        ob, info = vec.envs[i].reset(
            seed=int(spec["seed"]),
            map_id=int(spec["map_id"]),
            comp_mode=int(spec["comp_mode"]),
            n_per_team=n_per_team,
            phase_id=phase_id,
            ff_weight=ff_weight,
            opponent=(
                "champion"
                if opponent_actor is not None
                else f"rule_bot_{int(spec['opponent_personality'])}"
            ),
        )
        obs_list.append(ob)
        info_list.append(info)
        actor_team = int(spec["actor_team"])
        my_idx_list.append(_team_tank_indices(n_per_team, actor_team))
        opp_idx_list.append(_team_tank_indices(n_per_team, 1 - actor_team))

    h_my = (
        torch.zeros((m, n_per_team, actor.hidden_dim), dtype=torch.float32, device=device)
        if actor is not None
        else None
    )
    h_opp = (
        torch.zeros((m, n_per_team, opponent_actor.hidden_dim), dtype=torch.float32, device=device)
        if opponent_actor is not None
        else None
    )

    active = [True] * m
    fire_cmd = [0] * m
    fire_legal = [0] * m
    actual_shots = [0] * m
    stuck = [0] * m
    active_stuck = [0] * m
    wall_lt50m = [0] * m
    alive_steps = [0] * m
    cls_surv = [{c: 0 for c in CLASS_NAMES} for _ in range(m)]
    cls_tot = [{c: 0 for c in CLASS_NAMES} for _ in range(m)]
    wall_norm_thresh = 50.0 / 1500.0
    max_tanks = int(vec.envs[0].layout.max_tanks)

    for _ in range(max_decision_steps):
        active_slots = [i for i in range(m) if active[i]]
        if not active_slots:
            break
        k_act = len(active_slots)
        slot_tensor = torch.as_tensor(active_slots, dtype=torch.long, device=device)

        my_act_np = None
        if actor is not None and h_my is not None:
            my_batch = _stack_active_obs_to_torch(obs_list, my_idx_list, active_slots, device)
            h_my_in = h_my.index_select(0, slot_tensor).reshape(k_act * n_per_team, actor.hidden_dim)
            my_act, _, _, h_my_next = sample_masked_actions(
                actor, my_batch, h_my_in, deterministic=deterministic
            )
            my_act_np = my_act.cpu().numpy().astype(np.uint8).reshape(k_act, n_per_team, 4)
            h_my.index_copy_(0, slot_tensor, h_my_next.reshape(k_act, n_per_team, actor.hidden_dim))

        opp_act_np = None
        if opponent_actor is not None and h_opp is not None:
            opp_batch = _stack_active_obs_to_torch(obs_list, opp_idx_list, active_slots, device)
            h_opp_in = h_opp.index_select(0, slot_tensor).reshape(
                k_act * n_per_team, opponent_actor.hidden_dim
            )
            opp_act, _, _, h_opp_next = sample_masked_actions(
                opponent_actor, opp_batch, h_opp_in, deterministic=True
            )
            opp_act_np = opp_act.cpu().numpy().astype(np.uint8).reshape(k_act, n_per_team, 4)
            h_opp.index_copy_(
                0, slot_tensor, h_opp_next.reshape(k_act, n_per_team, opponent_actor.hidden_dim)
            )

        for pos, i in enumerate(active_slots):
            spec = match_specs[i]
            obs = obs_list[i]
            my_idx = my_idx_list[i]
            opp_idx = opp_idx_list[i]
            if opponent_actor is None:
                actions = vec.envs[i].rule_bot_actions(
                    personality_mode=int(spec["opponent_personality"])
                ).copy()
            else:
                actions = np.zeros((max_tanks, 4), dtype=np.uint8)
                assert opp_act_np is not None
                actions[opp_idx] = opp_act_np[pos]

            if my_act_np is not None:
                slot_my_act = my_act_np[pos]
            else:
                rb_my_p = int(spec["actor_rule_bot_personality"])
                slot_my_act = vec.envs[i].rule_bot_actions(personality_mode=rb_my_p)[my_idx].copy()
            actions[my_idx] = slot_my_act

            prev_ammo = [float(obs["self_vec"][tid, 9]) for tid in my_idx]
            prev_alive = [
                obs["self_vec"][tid, 11] > 0.5 and obs["self_vec"][tid, 12] < 0.5 for tid in my_idx
            ]
            for local_k, tid in enumerate(my_idx):
                sv = obs["self_vec"][tid]
                cls_idx = int(np.argmax(sv[19:23]))
                cls_name = CLASS_NAMES[cls_idx] if cls_idx < 4 else "Light"
                cls_tot[i][cls_name] += 1
                if prev_alive[local_k]:
                    alive_steps[i] += 1
                    cls_surv[i][cls_name] += 1
                    ox, oy = float(sv[0]), float(sv[1])
                    if min(ox, 1.0 - ox, oy, 1.0 - oy) < wall_norm_thresh:
                        wall_lt50m[i] += 1
                    if obs["action_masks"][tid, 25] == 1:
                        fire_legal[i] += 1
                    if slot_my_act[local_k, 3] == 1:
                        fire_cmd[i] += 1
                    if sv[16] > 0.5:
                        stuck[i] += 1
                        if slot_my_act[local_k, 0] < 8:
                            active_stuck[i] += 1

            next_ob, _, done, info = vec.envs[i].step(actions, ticks_per_step=6)
            for local_k, tid in enumerate(my_idx):
                if (
                    prev_alive[local_k]
                    and prev_ammo[local_k] - float(next_ob["self_vec"][tid, 9]) > 1e-6
                ):
                    actual_shots[i] += 1
            obs_list[i] = next_ob
            info_list[i] = info
            if done:
                active[i] = False

    results: List[Dict[str, Any]] = []
    for i, spec in enumerate(match_specs):
        obs = obs_list[i]
        info = info_list[i]
        my_idx = my_idx_list[i]
        disabled_by_ammo_tanks = 0
        for tid in my_idx:
            sv = obs["self_vec"][tid]
            if sv[12] > 0.5 and sv[9] <= 1e-6:
                disabled_by_ammo_tanks += 1

        actor_team = int(spec["actor_team"])
        winner = int(info["winner"])
        if winner == actor_team:
            score = 1.0
        elif winner == 2:
            score = 0.5
        else:
            score = 0.0

        results.append(
            {
                "opponent": spec.get("p_name", "champion"),
                "seed": int(spec["seed"]),
                "map_id": MAP_NAMES.get(int(spec["map_id"]), f"map_{spec['map_id']}"),
                "composition": COMP_NAMES.get(int(spec["comp_mode"]), f"comp_{spec['comp_mode']}"),
                "actor_team": actor_team,
                "winner": winner,
                "score": score,
                "done_code": int(info["done"]),
                "duration_s": float(info["tick"]) / 30.0,
                "state_hash": f"{int(info['state_hash']):#018x}",
                "fire_cmd_steps": fire_cmd[i],
                "fire_legal_steps": fire_legal[i],
                "actual_shots_fired": actual_shots[i],
                "stuck_steps": stuck[i],
                "active_stuck_steps": active_stuck[i],
                "wall_lt50m_steps": wall_lt50m[i],
                "alive_tank_steps": alive_steps[i],
                "disabled_by_ammo_tanks": disabled_by_ammo_tanks,
                "class_survival_steps": cls_surv[i],
                "class_total_steps": cls_tot[i],
            }
        )
    return results


def evaluate_gauntlet(
    actor: Optional[TankActorNet],
    device: torch.device,
    seeds: Sequence[int] = (1001, 1002, 1003, 1004),
    n_per_team: int = 2,
    comps: Sequence[Tuple[int, str]] = HET_2V2_COMPS,
    opponent_actor: Optional[TankActorNet] = None,
    batch_size: int = 16,
    deterministic: bool = True,
    phase_id: float = 2.0,
    ff_weight: float = 1.0,
    rule_bot_personalities: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Runs full mirrored 4-personality mini-gauntlet + returns (metrics, behavior_audit, replays)."""
    rb_tuple = tuple(int(x) for x in rule_bot_personalities) if rule_bot_personalities else None
    if rb_tuple is None and actor is None:
        raise ValueError("evaluate_gauntlet requires `actor` unless `rule_bot_personalities` is provided")
    eval_actor = None if rb_tuple is not None else actor
    if eval_actor is not None:
        eval_actor.eval()
    if opponent_actor is not None:
        opponent_actor.eval()

    rule_specs: List[Dict[str, Any]] = []
    for pi, (p_name, p_id) in enumerate(PERSONALITIES.items()):
        for si, seed in enumerate(seeds):
            map_id = si % 3
            comp_mode, _ = comps[(si // 3 + pi) % len(comps)]
            rb_my_p = rb_tuple[(pi + si) % len(rb_tuple)] if rb_tuple is not None else None
            for side in (0, 1):
                spec_row: Dict[str, Any] = {
                    "p_name": p_name,
                    "opponent_personality": p_id,
                    "seed": seed,
                    "map_id": map_id,
                    "comp_mode": comp_mode,
                    "actor_team": side,
                }
                if rb_my_p is not None:
                    spec_row["actor_rule_bot_personality"] = rb_my_p
                rule_specs.append(spec_row)

    champ_specs: List[Dict[str, Any]] = []
    if opponent_actor is not None:
        for si, seed in enumerate(seeds):
            comp_mode, _ = comps[si % len(comps)]
            for side in (0, 1):
                champ_specs.append(
                    {
                        "p_name": "champion",
                        "opponent_personality": 1,
                        "seed": seed,
                        "map_id": si % 3,
                        "comp_mode": comp_mode,
                        "actor_team": side,
                    }
                )

    vec_n = max(1, min(batch_size, max(len(rule_specs), len(champ_specs), 1)))
    vec = TankVexVecEnv(num_envs=vec_n)

    per_p_acc: Dict[str, Dict[str, Any]] = {
        p_name: {"wins": 0.0, "games": 0, "draws": 0, "timeouts": 0}
        for p_name in PERSONALITIES
    }
    replay_samples: List[Dict[str, Any]] = []

    tot_wins = 0.0
    tot_games = 0
    tot_draws = 0
    tot_timeouts = 0
    tot_dur = 0.0
    tot_fire_cmd = 0
    tot_fire_legal = 0
    tot_actual_shots = 0
    tot_stuck = 0
    tot_active_stuck = 0
    tot_wall_lt50m = 0
    tot_alive_steps = 0
    tot_ammo0_disabled = 0
    cls_surv = {c: 0 for c in CLASS_NAMES}
    cls_tot = {c: 0 for c in CLASS_NAMES}

    try:
        for start in range(0, len(rule_specs), vec_n):
            chunk = rule_specs[start : start + vec_n]
            chunk_res = _run_batched_matches(
                vec=vec,
                actor=eval_actor,
                device=device,
                match_specs=chunk,
                n_per_team=n_per_team,
                opponent_actor=None,
                deterministic=deterministic,
                phase_id=phase_id,
                ff_weight=ff_weight,
            )
            for res in chunk_res:
                p_name = str(res["opponent"])
                acc = per_p_acc[p_name]
                acc["wins"] += res["score"]
                acc["games"] += 1
                tot_wins += res["score"]
                tot_games += 1
                tot_dur += res["duration_s"]
                tot_fire_cmd += res["fire_cmd_steps"]
                tot_fire_legal += res["fire_legal_steps"]
                tot_actual_shots += res["actual_shots_fired"]
                tot_stuck += res["stuck_steps"]
                tot_active_stuck += res["active_stuck_steps"]
                tot_wall_lt50m += res.get("wall_lt50m_steps", 0)
                tot_alive_steps += res["alive_tank_steps"]
                tot_ammo0_disabled += res["disabled_by_ammo_tanks"]
                for c in CLASS_NAMES:
                    cls_surv[c] += res["class_survival_steps"][c]
                    cls_tot[c] += res["class_total_steps"][c]
                if res["winner"] == 2:
                    acc["draws"] += 1
                    tot_draws += 1
                if res["done_code"] == 2:
                    acc["timeouts"] += 1
                    tot_timeouts += 1
                if len(replay_samples) < 8:
                    replay_samples.append(
                        {
                            "opponent": p_name,
                            "seed": res["seed"],
                            "map_id": res["map_id"],
                            "composition": res["composition"],
                            "actor_team": res["actor_team"],
                            "winner": res["winner"],
                            "duration_s": res["duration_s"],
                            "state_hash": res["state_hash"],
                        }
                    )

        prev_champ_wr: Optional[float] = None
        if opponent_actor is not None and eval_actor is not None and champ_specs:
            cw = 0.0
            cg = 0
            for start in range(0, len(champ_specs), vec_n):
                chunk = champ_specs[start : start + vec_n]
                chunk_res = _run_batched_matches(
                    vec=vec,
                    actor=actor,
                    device=device,
                    match_specs=chunk,
                    n_per_team=n_per_team,
                    opponent_actor=opponent_actor,
                    deterministic=deterministic,
                    phase_id=phase_id,
                    ff_weight=ff_weight,
                )
                for res in chunk_res:
                    cw += res["score"]
                    cg += 1
            prev_champ_wr = cw / max(1, cg)
    finally:
        vec.close()

    per_personality: Dict[str, Any] = {}
    for p_name in PERSONALITIES:
        acc = per_p_acc[p_name]
        ci_lo, ci_hi = wilson_ci95(acc["wins"], acc["games"])
        per_personality[p_name] = {
            "games": acc["games"],
            "win_rate": acc["wins"] / max(1, acc["games"]),
            "ci95": [ci_lo, ci_hi],
            "draws": acc["draws"],
            "timeouts": acc["timeouts"],
        }

    agg_lo, agg_hi = wilson_ci95(tot_wins, tot_games)
    metrics = {
        "seed_suite_version": SEED_SUITE_VERSION,
        "n_per_team": n_per_team,
        "total_games": tot_games,
        "aggregate_win_rate": tot_wins / max(1, tot_games),
        "aggregate_ci95": [agg_lo, agg_hi],
        "draw_rate": tot_draws / max(1, tot_games),
        "timeout_rate": tot_timeouts / max(1, tot_games),
        "avg_duration_s": tot_dur / max(1, tot_games),
        "vs_prev_champion_win_rate": prev_champ_wr,
        "eval_actor_mode": (
            f"rule_bot_{','.join(str(x) for x in rb_tuple)}" if rb_tuple is not None else "neural_actor"
        ),
        "eval_deterministic": bool(deterministic),
        "eval_phase_id": float(phase_id),
        "eval_ff_weight": float(ff_weight),
        "per_personality": per_personality,
    }
    behavior_audit = {
        "fire_utilization_rate": tot_fire_cmd / max(1, tot_fire_legal),
        "actual_shots_fired": tot_actual_shots,
        "actual_fire_rate": tot_actual_shots / max(1, tot_fire_legal),
        "stuck_step_rate": tot_stuck / max(1, tot_alive_steps),
        "active_stuck_step_rate": tot_active_stuck / max(1, tot_alive_steps),
        "wall_lt50m_pct": (tot_wall_lt50m / max(1, tot_alive_steps)) * 100.0,
        "disabled_by_ammo_count": tot_ammo0_disabled,
        "per_class_survival_frac": {
            c: (cls_surv[c] / cls_tot[c]) if cls_tot[c] > 0 else None for c in CLASS_NAMES
        },
    }
    return metrics, behavior_audit, replay_samples
