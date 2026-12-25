"""TankVex M4 4-Personality RuleBot Mini-Gauntlet Evaluator & Behavior Audit JSON.

Evaluates a fog-safe `TankActorNet` on fixed mirrored seed suites across heterogeneous
2v2 compositions (Light+Heavy, Light+Medium, Medium+Heavy) against all 4 RuleBot
personalities (Brawler, Flanker, Defensive, SniperOverwatch) with Wilson 95% CI and
per-class behavior audit metrics (survival, stuck rate, fire-mask rate, ammo-0 disables).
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

from training.env_ffi import COMP_NAMES, MAP_NAMES, TankVexEnv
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
) -> Dict[str, Any]:
    """Runs one deterministic match with `actor` on `actor_team` (0 or 1)."""
    obs, info = env.reset(
        seed=seed,
        map_id=map_id,
        comp_mode=comp_mode,
        n_per_team=n_per_team,
        phase_id=2.0,
        ff_weight=1.0,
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
    stuck_steps = 0
    alive_tank_steps = 0
    disabled_by_ammo_tanks = 0
    class_survival_steps = {c: 0 for c in CLASS_NAMES}
    class_total_steps = {c: 0 for c in CLASS_NAMES}

    steps_run = 0
    done = False
    for _ in range(max_decision_steps):
        if opponent_actor is None:
            actions = env.rule_bot_actions(personality_mode=opponent_personality).copy()
        else:
            actions = np.zeros((20, 4), dtype=np.uint8)
            opp_t = _obs_slice_to_torch(obs, opp_idx, device)
            opp_act, _, _, h_opp = sample_masked_actions(
                opponent_actor, opp_t, h_opp, deterministic=True
            )
            actions[opp_idx] = opp_act.cpu().numpy().astype(np.uint8)

        my_t = _obs_slice_to_torch(obs, my_idx, device)
        my_act, _, _, h_my = sample_masked_actions(actor, my_t, h_my, deterministic=True)
        my_act_np = my_act.cpu().numpy().astype(np.uint8)
        actions[my_idx] = my_act_np

        for local_k, tid in enumerate(my_idx):
            sv = obs["self_vec"][tid]
            cls_idx = int(np.argmax(sv[19:23]))
            cls_name = CLASS_NAMES[cls_idx] if cls_idx < 4 else "Light"
            class_total_steps[cls_name] += 1
            if sv[11] > 0.5 and sv[12] < 0.5:
                alive_tank_steps += 1
                class_survival_steps[cls_name] += 1
                if obs["action_masks"][tid, 25] == 1:
                    fire_legal_steps += 1
                if my_act_np[local_k, 3] == 1:
                    fire_cmd_steps += 1
                if sv[16] > 0.5:
                    stuck_steps += 1

        obs, _, done, info = env.step(actions, ticks_per_step=6)
        steps_run += 1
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
        "stuck_steps": stuck_steps,
        "alive_tank_steps": alive_tank_steps,
        "disabled_by_ammo_tanks": disabled_by_ammo_tanks,
        "class_survival_steps": class_survival_steps,
        "class_total_steps": class_total_steps,
    }


def evaluate_gauntlet(
    actor: TankActorNet,
    device: torch.device,
    seeds: Sequence[int] = (1001, 1002, 1003, 1004),
    n_per_team: int = 2,
    comps: Sequence[Tuple[int, str]] = HET_2V2_COMPS,
    opponent_actor: Optional[TankActorNet] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Runs full mirrored 4-personality mini-gauntlet + returns (metrics, behavior_audit, replays)."""
    actor.eval()
    if opponent_actor is not None:
        opponent_actor.eval()

    env = TankVexEnv(map_id=0)
    per_personality: Dict[str, Any] = {}
    replay_samples: List[Dict[str, Any]] = []

    tot_wins = 0.0
    tot_games = 0
    tot_draws = 0
    tot_timeouts = 0
    tot_dur = 0.0
    tot_fire_cmd = 0
    tot_fire_legal = 0
    tot_stuck = 0
    tot_alive_steps = 0
    tot_ammo0_disabled = 0
    cls_surv = {c: 0 for c in CLASS_NAMES}
    cls_tot = {c: 0 for c in CLASS_NAMES}

    try:
        for p_name, p_id in PERSONALITIES.items():
            p_wins = 0.0
            p_games = 0
            p_draws = 0
            p_timeouts = 0
            for si, seed in enumerate(seeds):
                comp_mode, _ = comps[si % len(comps)]
                map_id = si % 3
                for side in (0, 1):
                    res = run_mirrored_match(
                        env=env,
                        actor=actor,
                        device=device,
                        seed=seed,
                        map_id=map_id,
                        comp_mode=comp_mode,
                        n_per_team=n_per_team,
                        opponent_personality=p_id,
                        actor_team=side,
                    )
                    p_wins += res["score"]
                    p_games += 1
                    tot_wins += res["score"]
                    tot_games += 1
                    tot_dur += res["duration_s"]
                    tot_fire_cmd += res["fire_cmd_steps"]
                    tot_fire_legal += res["fire_legal_steps"]
                    tot_stuck += res["stuck_steps"]
                    tot_alive_steps += res["alive_tank_steps"]
                    tot_ammo0_disabled += res["disabled_by_ammo_tanks"]
                    for c in CLASS_NAMES:
                        cls_surv[c] += res["class_survival_steps"][c]
                        cls_tot[c] += res["class_total_steps"][c]
                    if res["winner"] == 2:
                        p_draws += 1
                        tot_draws += 1
                    if res["done_code"] == 2:
                        p_timeouts += 1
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
            ci_lo, ci_hi = wilson_ci95(p_wins, p_games)
            per_personality[p_name] = {
                "games": p_games,
                "win_rate": p_wins / max(1, p_games),
                "ci95": [ci_lo, ci_hi],
                "draws": p_draws,
                "timeouts": p_timeouts,
            }

        prev_champ_wr: Optional[float] = None
        if opponent_actor is not None:
            cw = 0.0
            cg = 0
            for si, seed in enumerate(seeds):
                comp_mode, _ = comps[si % len(comps)]
                for side in (0, 1):
                    res = run_mirrored_match(
                        env=env,
                        actor=actor,
                        device=device,
                        seed=seed,
                        map_id=si % 3,
                        comp_mode=comp_mode,
                        n_per_team=n_per_team,
                        opponent_personality=1,
                        actor_team=side,
                        opponent_actor=opponent_actor,
                    )
                    cw += res["score"]
                    cg += 1
            prev_champ_wr = cw / max(1, cg)
    finally:
        env.close()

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
        "per_personality": per_personality,
    }
    behavior_audit = {
        "fire_utilization_rate": tot_fire_cmd / max(1, tot_fire_legal),
        "stuck_step_rate": tot_stuck / max(1, tot_alive_steps),
        "disabled_by_ammo_count": tot_ammo0_disabled,
        "per_class_survival_frac": {
            c: (cls_surv[c] / cls_tot[c]) if cls_tot[c] > 0 else None for c in CLASS_NAMES
        },
    }
    return metrics, behavior_audit, replay_samples
