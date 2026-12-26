"""TankVex M4 Immutable Versioned Checkpoint Registry & Promotion Gate.

Every registered checkpoint writes an immutable JSON manifest alongside its `.pt` weights
containing simulator commit, schema versions, config hash, seed suite version, opponent pool,
gauntlet metrics, behavior audit summary, replay sample hashes, and promotion verdict.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

REGISTRY_SCHEMA_VERSION = 1
CLASS_TABLE_VERSION = 1
MAP_VERSION = 1
RULE_BOT_VERSION = 2  # v2 = anti-stalemate valley bypass waypoints


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def evaluate_promotion_gate(
    gauntlet_metrics: Dict[str, Any],
    prev_champion_wr: Optional[float] = None,
    min_aggregate_wr: float = 0.55,
    min_per_personality_wr: float = 0.40,
    min_vs_prev_champion_wr: float = 0.50,
    behavior_audit: Optional[Dict[str, Any]] = None,
    min_fire_rate: float = 0.05,
    max_draw_rate: float = 0.20,
    max_stuck_rate: float = 0.05,
) -> Dict[str, Any]:
    """Evaluates M4 promotion gate: aggregate WR, anti-collapse, vs prev champion, & 5-gate behavior."""
    agg_wr = float(gauntlet_metrics.get("aggregate_win_rate", 0.0))
    draw_rate = float(gauntlet_metrics.get("draw_rate", 0.0))
    per_p = gauntlet_metrics.get("per_personality", {})
    worst_p_name = "none"
    worst_p_wr = 1.0
    for name, stats in per_p.items():
        wr = float(stats.get("win_rate", 0.0))
        if wr < worst_p_wr:
            worst_p_wr = wr
            worst_p_name = name
    if not per_p:
        worst_p_wr = 0.0

    pass_agg = agg_wr >= min_aggregate_wr
    pass_floor = worst_p_wr >= min_per_personality_wr
    pass_prev = True if prev_champion_wr is None else (prev_champion_wr >= min_vs_prev_champion_wr)

    if behavior_audit is not None:
        fire_rate = float(behavior_audit.get("fire_utilization_rate", 0.0))
        stuck_rate = float(behavior_audit.get("stuck_step_rate", 1.0))
        pass_fire = fire_rate >= min_fire_rate
        pass_draw = draw_rate <= max_draw_rate
        pass_stuck = stuck_rate <= max_stuck_rate
    else:
        fire_rate = None
        stuck_rate = None
        pass_fire = False
        pass_draw = False
        pass_stuck = False

    promoted = bool(pass_agg and pass_floor and pass_prev and pass_fire and pass_draw and pass_stuck)

    return {
        "promoted": promoted,
        "aggregate_win_rate": agg_wr,
        "min_aggregate_wr_gate": min_aggregate_wr,
        "pass_aggregate": pass_agg,
        "worst_personality": worst_p_name,
        "worst_personality_win_rate": worst_p_wr,
        "min_personality_wr_gate": min_per_personality_wr,
        "pass_anti_collapse": pass_floor,
        "vs_prev_champion_win_rate": prev_champion_wr,
        "pass_vs_prev_champion": pass_prev,
        "fire_utilization_rate": fire_rate,
        "draw_rate": draw_rate,
        "stuck_step_rate": stuck_rate,
        "pass_fire": pass_fire,
        "pass_draw": pass_draw,
        "pass_stuck": pass_stuck,
    }


class CheckpointRegistry:
    """Append-only immutable checkpoint registry (never overwrites existing checkpoint IDs)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "registry_index.jsonl"

    def register(
        self,
        ckpt_id: str,
        trainer_state: Dict[str, Any],
        sim_commit: str,
        abi_version: int,
        obs_schema_version: int,
        config: Dict[str, Any],
        seed_suite_version: str,
        opponent_pool: List[str],
        gauntlet_metrics: Dict[str, Any],
        behavior_audit: Dict[str, Any],
        replay_samples: List[Dict[str, Any]],
        promotion_gate: Dict[str, Any],
    ) -> Path:
        ckpt_dir = self.root_dir / ckpt_id
        if ckpt_dir.exists():
            raise FileExistsError(
                f"Immutable registry violation: checkpoint '{ckpt_id}' already exists at {ckpt_dir}"
            )
        ckpt_dir.mkdir(parents=True, exist_ok=False)

        weights_path = ckpt_dir / "checkpoint.pt"
        torch.save(trainer_state, str(weights_path))
        weights_sha = sha256_file(weights_path)

        manifest = {
            "registry_schema_version": REGISTRY_SCHEMA_VERSION,
            "checkpoint_id": ckpt_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sim_commit": sim_commit,
            "abi_version": abi_version,
            "obs_schema_version": obs_schema_version,
            "map_version": MAP_VERSION,
            "class_table_version": CLASS_TABLE_VERSION,
            "rule_bot_version": RULE_BOT_VERSION,
            "config_hash": sha256_json(config),
            "config": config,
            "seed_suite_version": seed_suite_version,
            "opponent_pool": opponent_pool,
            "weights_file": weights_path.name,
            "weights_sha256": weights_sha,
            "gauntlet_metrics": gauntlet_metrics,
            "behavior_audit": behavior_audit,
            "replay_samples": replay_samples,
            "promotion_gate": promotion_gate,
        }

        manifest_path = ckpt_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        summary_line = {
            "checkpoint_id": ckpt_id,
            "created_utc": manifest["created_utc"],
            "sim_commit": sim_commit,
            "weights_sha256": weights_sha,
            "aggregate_win_rate": promotion_gate["aggregate_win_rate"],
            "worst_personality_win_rate": promotion_gate["worst_personality_win_rate"],
            "promoted": promotion_gate["promoted"],
        }
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary_line, sort_keys=True) + "\n")

        return manifest_path

    def latest_champion_weights(self) -> Optional[Path]:
        if not self.index_path.exists():
            return None
        champ_id = None
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("promoted"):
                champ_id = row["checkpoint_id"]
        if champ_id is None:
            return None
        p = self.root_dir / champ_id / "checkpoint.pt"
        return p if p.exists() else None
