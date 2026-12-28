"""TankVex M3 Zero-Copy C ABI (ctypes + NumPy) Environment & Vectorized Harness.

Single Source of Simulation Truth: all physics, fog-of-war, LOS, and combat math
execute inside Rust `tank_core` via `libtank_ffi`. Python never reimplements sim math.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXPECTED_ABI_VERSION = 1
EXPECTED_OBS_SCHEMA_VERSION = 13
TANK_EVENT_KIND_COUNT = 14
EVENT_KIND_NAMES = (
    "none",
    "dust_cosmetic",
    "first_contact",
    "ricochet",
    "non_penetration",
    "penetration",
    "flank_hit",
    "module_disabled",
    "tank_destroyed",
    "friendly_fire",
    "crew_ko",
    "ammo_rack",
    "fire_start",
    "fire_burnout",
)

TANK_OK = 0
TANK_ERR_NULL_PTR = -1
TANK_ERR_INVALID_ARG = -2
TANK_ERR_BUFFER_TOO_SMALL = -3
TANK_ERR_PANIC = -4
TANK_ERR_MAP_LOAD = -5

MAP_NAMES = {
    0: "dust_valley_v1",
    1: "dust_valley_v1_var1",
    2: "dust_valley_v1_var2",
    3: "procedural_1500m",
}

COMP_NAMES = {
    0: "balanced_lmh",
    1: "light_medium",
    2: "medium_heavy",
    3: "light_heavy",
    4: "mixed_with_arty",
}


class TankAbiLayout(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("obs_schema_version", ctypes.c_uint32),
        ("max_tanks", ctypes.c_uint32),
        ("decision_interval_ticks", ctypes.c_uint32),
        ("self_dim", ctypes.c_uint32),
        ("terrain_dim", ctypes.c_uint32),
        ("max_ally_slots", ctypes.c_uint32),
        ("ally_token_dim", ctypes.c_uint32),
        ("max_enemy_slots", ctypes.c_uint32),
        ("enemy_token_dim", ctypes.c_uint32),
        ("global_dim", ctypes.c_uint32),
        ("critic_token_dim", ctypes.c_uint32),
        ("action_dim", ctypes.c_uint32),
        ("action_mask_dim", ctypes.c_uint32),
    ]


class TankStepInfo(ctypes.Structure):
    _fields_ = [
        ("tick", ctypes.c_uint32),
        ("active_tanks", ctypes.c_uint32),
        ("done", ctypes.c_uint8),
        ("winner", ctypes.c_uint8),
        ("team0_alive", ctypes.c_uint8),
        ("team1_alive", ctypes.c_uint8),
        ("_pad", ctypes.c_uint32),
        ("state_hash", ctypes.c_uint64),
    ]


class TankObsBuffers(ctypes.Structure):
    _fields_ = [
        ("obs_self", ctypes.POINTER(ctypes.c_float)),
        ("obs_self_len", ctypes.c_size_t),
        ("obs_terrain", ctypes.POINTER(ctypes.c_float)),
        ("obs_terrain_len", ctypes.c_size_t),
        ("obs_ally", ctypes.POINTER(ctypes.c_float)),
        ("obs_ally_len", ctypes.c_size_t),
        ("obs_ally_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("obs_ally_mask_len", ctypes.c_size_t),
        ("obs_enemy", ctypes.POINTER(ctypes.c_float)),
        ("obs_enemy_len", ctypes.c_size_t),
        ("obs_enemy_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("obs_enemy_mask_len", ctypes.c_size_t),
        ("obs_global", ctypes.POINTER(ctypes.c_float)),
        ("obs_global_len", ctypes.c_size_t),
        ("critic_tokens", ctypes.POINTER(ctypes.c_float)),
        ("critic_tokens_len", ctypes.c_size_t),
        ("critic_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("critic_mask_len", ctypes.c_size_t),
        ("action_masks", ctypes.POINTER(ctypes.c_uint8)),
        ("action_masks_len", ctypes.c_size_t),
        ("fire_mask_reasons", ctypes.POINTER(ctypes.c_uint8)),
        ("fire_mask_reasons_len", ctypes.c_size_t),
    ]


class TankRewardBuffers(ctypes.Structure):
    _fields_ = [
        ("r_win", ctypes.POINTER(ctypes.c_float)),
        ("r_win_len", ctypes.c_size_t),
        ("r_hp", ctypes.POINTER(ctypes.c_float)),
        ("r_hp_len", ctypes.c_size_t),
        ("r_ff", ctypes.POINTER(ctypes.c_float)),
        ("r_ff_len", ctypes.c_size_t),
    ]


@dataclass
class EpisodeMetadata:
    sim_commit: str
    map_id: str
    composition: str
    seed: int
    opponent: str
    n_per_team: int


def detect_sim_commit(repo_root: Optional[Path] = None) -> str:
    env_sha = os.environ.get("GITHUB_SHA")
    if env_sha:
        return env_sha[:8]
    root = repo_root or Path(__file__).resolve().parent.parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "local"


def default_lib_path(repo_root: Optional[Path] = None) -> Path:
    root = repo_root or Path(__file__).resolve().parent.parent
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        fname = "libtank_ffi.dylib"
    elif sys_name == "windows":
        fname = "tank_ffi.dll"
    else:
        fname = "libtank_ffi.so"
    for profile in ("release", "debug"):
        cand = root / "target" / profile / fname
        if cand.exists():
            return cand
    return root / "target" / "release" / fname


def _load_cdylib(lib_path: Optional[Path] = None) -> Tuple[ctypes.CDLL, TankAbiLayout]:
    path = Path(lib_path) if lib_path is not None else default_lib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"tank_ffi shared library not found at {path}. "
            "Build it first with: cargo build --release -p tank_ffi"
        )
    lib = ctypes.CDLL(str(path))

    lib.tank_ffi_get_layout.argtypes = [ctypes.POINTER(TankAbiLayout)]
    lib.tank_ffi_get_layout.restype = ctypes.c_int32

    lib.tank_env_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.tank_env_create.restype = ctypes.c_int32

    lib.tank_env_destroy.argtypes = [ctypes.c_void_p]
    lib.tank_env_destroy.restype = ctypes.c_int32

    lib.tank_env_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(TankObsBuffers),
        ctypes.POINTER(TankStepInfo),
    ]
    lib.tank_env_reset.restype = ctypes.c_int32

    lib.tank_env_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(TankObsBuffers),
        ctypes.POINTER(TankRewardBuffers),
        ctypes.POINTER(TankStepInfo),
    ]
    lib.tank_env_step.restype = ctypes.c_int32

    lib.tank_env_rule_bot_actions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.tank_env_rule_bot_actions.restype = ctypes.c_int32

    lib.tank_env_state_hash.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.tank_env_state_hash.restype = ctypes.c_int32
    lib.tank_env_get_event_counts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.tank_env_get_event_counts.restype = ctypes.c_int32

    layout = TankAbiLayout()
    rc = lib.tank_ffi_get_layout(ctypes.byref(layout))
    if rc != TANK_OK:
        raise RuntimeError(f"tank_ffi_get_layout failed with error code {rc}")
    if layout.abi_version != EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"ABI version mismatch: lib={layout.abi_version}, expected={EXPECTED_ABI_VERSION}"
        )
    if layout.obs_schema_version != EXPECTED_OBS_SCHEMA_VERSION:
        raise RuntimeError(
            f"Obs schema version mismatch: lib={layout.obs_schema_version}, "
            f"expected={EXPECTED_OBS_SCHEMA_VERSION}"
        )
    return lib, layout


class TankVexEnv:
    """Single deterministic TankVex environment backed by preallocated zero-copy NumPy buffers."""

    def __init__(
        self,
        map_id: int = 0,
        lib_path: Optional[Path] = None,
        sim_commit: Optional[str] = None,
    ) -> None:
        self._lib, self.layout = _load_cdylib(lib_path)
        self.sim_commit = sim_commit or detect_sim_commit()
        self._handle = ctypes.c_void_p()
        rc = self._lib.tank_env_create(ctypes.c_uint32(map_id), ctypes.byref(self._handle))
        if rc != TANK_OK or not self._handle.value:
            raise RuntimeError(f"tank_env_create failed with error code {rc}")

        n = self.layout.max_tanks
        self.obs_self = np.zeros((n, self.layout.self_dim), dtype=np.float32)
        self.obs_terrain = np.zeros((n, self.layout.terrain_dim), dtype=np.float32)
        self.obs_ally = np.zeros(
            (n, self.layout.max_ally_slots, self.layout.ally_token_dim), dtype=np.float32
        )
        self.obs_ally_mask = np.zeros((n, self.layout.max_ally_slots), dtype=np.uint8)
        self.obs_enemy = np.zeros(
            (n, self.layout.max_enemy_slots, self.layout.enemy_token_dim), dtype=np.float32
        )
        self.obs_enemy_mask = np.zeros((n, self.layout.max_enemy_slots), dtype=np.uint8)
        self.obs_global = np.zeros((n, self.layout.global_dim), dtype=np.float32)
        self.critic_tokens = np.zeros((n, self.layout.critic_token_dim), dtype=np.float32)
        self.critic_mask = np.zeros((n,), dtype=np.uint8)
        self.action_masks = np.zeros((n, self.layout.action_mask_dim), dtype=np.uint8)
        self.fire_mask_reasons = np.zeros((n,), dtype=np.uint8)

        self.r_win = np.zeros((n,), dtype=np.float32)
        self.r_hp = np.zeros((n,), dtype=np.float32)
        self.r_ff = np.zeros((n,), dtype=np.float32)
        self._rule_actions = np.zeros((n, self.layout.action_dim), dtype=np.uint8)

        self._obs_c = TankObsBuffers(
            obs_self=self.obs_self.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obs_self_len=self.obs_self.size,
            obs_terrain=self.obs_terrain.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obs_terrain_len=self.obs_terrain.size,
            obs_ally=self.obs_ally.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obs_ally_len=self.obs_ally.size,
            obs_ally_mask=self.obs_ally_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            obs_ally_mask_len=self.obs_ally_mask.size,
            obs_enemy=self.obs_enemy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obs_enemy_len=self.obs_enemy.size,
            obs_enemy_mask=self.obs_enemy_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            obs_enemy_mask_len=self.obs_enemy_mask.size,
            obs_global=self.obs_global.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obs_global_len=self.obs_global.size,
            critic_tokens=self.critic_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            critic_tokens_len=self.critic_tokens.size,
            critic_mask=self.critic_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            critic_mask_len=self.critic_mask.size,
            action_masks=self.action_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            action_masks_len=self.action_masks.size,
            fire_mask_reasons=self.fire_mask_reasons.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            fire_mask_reasons_len=self.fire_mask_reasons.size,
        )
        self._rew_c = TankRewardBuffers(
            r_win=self.r_win.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_win_len=self.r_win.size,
            r_hp=self.r_hp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_hp_len=self.r_hp.size,
            r_ff=self.r_ff.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_ff_len=self.r_ff.size,
        )
        self._info_c = TankStepInfo()
        self.metadata: Optional[EpisodeMetadata] = None

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.tank_env_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def _obs_dict(self) -> Dict[str, np.ndarray]:
        return {
            "self_vec": self.obs_self,
            "terrain": self.obs_terrain,
            "ally_tokens": self.obs_ally,
            "ally_mask": self.obs_ally_mask,
            "enemy_tokens": self.obs_enemy,
            "enemy_mask": self.obs_enemy_mask,
            "global_vec": self.obs_global,
            "critic_tokens": self.critic_tokens,
            "critic_mask": self.critic_mask,
            "action_masks": self.action_masks,
            "fire_mask_reasons": self.fire_mask_reasons,
        }

    def _info_dict(self) -> Dict[str, object]:
        return {
            "tick": int(self._info_c.tick),
            "active_tanks": int(self._info_c.active_tanks),
            "done": int(self._info_c.done),
            "winner": int(self._info_c.winner),
            "team0_alive": int(self._info_c.team0_alive),
            "team1_alive": int(self._info_c.team1_alive),
            "state_hash": int(self._info_c.state_hash),
            "metadata": self.metadata,
        }

    def reset(
        self,
        seed: int = 42,
        map_id: int = 0,
        comp_mode: int = 0,
        n_per_team: int = 10,
        phase_id: float = 2.0,
        ff_weight: float = 1.0,
        opponent: str = "self_play",
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
        rc = self._lib.tank_env_reset(
            self._handle,
            ctypes.c_uint64(seed),
            ctypes.c_uint32(map_id),
            ctypes.c_uint32(comp_mode),
            ctypes.c_uint32(n_per_team),
            ctypes.c_float(phase_id),
            ctypes.c_float(ff_weight),
            ctypes.byref(self._obs_c),
            ctypes.byref(self._info_c),
        )
        if rc != TANK_OK:
            raise RuntimeError(f"tank_env_reset failed with error code {rc}")
        self.metadata = EpisodeMetadata(
            sim_commit=self.sim_commit,
            map_id=MAP_NAMES.get(map_id, f"map_{map_id}"),
            composition=COMP_NAMES.get(comp_mode, f"comp_{comp_mode}"),
            seed=seed,
            opponent=opponent,
            n_per_team=n_per_team,
        )
        return self._obs_dict(), self._info_dict()

    def step(
        self,
        actions: np.ndarray,
        ticks_per_step: int = 6,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], bool, Dict[str, object]]:
        act_arr = np.ascontiguousarray(actions, dtype=np.uint8)
        rc = self._lib.tank_env_step(
            self._handle,
            act_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(act_arr.size),
            ctypes.c_uint32(ticks_per_step),
            ctypes.byref(self._obs_c),
            ctypes.byref(self._rew_c),
            ctypes.byref(self._info_c),
        )
        if rc != TANK_OK:
            raise RuntimeError(f"tank_env_step failed with error code {rc}")
        rewards = {
            "r_win": self.r_win,
            "r_hp": self.r_hp,
            "r_ff": self.r_ff,
            "r_total": self.r_win + self.r_hp + self.r_ff,
        }
        return self._obs_dict(), rewards, bool(self._info_c.done != 0), self._info_dict()

    def rule_bot_actions(self, personality_mode: int = 0) -> np.ndarray:
        rc = self._lib.tank_env_rule_bot_actions(
            self._handle,
            ctypes.c_uint32(personality_mode),
            self._rule_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(self._rule_actions.size),
        )
        if rc != TANK_OK:
            raise RuntimeError(f"tank_env_rule_bot_actions failed with error code {rc}")
        return self._rule_actions

    def get_event_counts(self) -> Dict[str, int]:
        buf = np.zeros(TANK_EVENT_KIND_COUNT, dtype=np.uint32)
        rc = self._lib.tank_env_get_event_counts(
            self._handle,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_size_t(buf.size),
        )
        if rc != TANK_OK:
            raise RuntimeError(f"tank_env_get_event_counts failed with error code {rc}")
        return {name: int(buf[i]) for i, name in enumerate(EVENT_KIND_NAMES)}

    def state_hash(self) -> int:
        out = ctypes.c_uint64(0)
        rc = self._lib.tank_env_state_hash(self._handle, ctypes.byref(out))
        if rc != TANK_OK:
            raise RuntimeError(f"tank_env_state_hash failed with error code {rc}")
        return int(out.value)


class TankVexVecEnv:
    """Synchronous vectorized wrapper over N independent Rust TankVexEnv handles."""

    def __init__(
        self,
        num_envs: int,
        map_ids: Optional[Sequence[int]] = None,
        lib_path: Optional[Path] = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = num_envs
        sim_commit = detect_sim_commit()
        ids = list(map_ids) if map_ids is not None else [i % 3 for i in range(num_envs)]
        self.envs: List[TankVexEnv] = [
            TankVexEnv(map_id=ids[i % len(ids)], lib_path=lib_path, sim_commit=sim_commit)
            for i in range(num_envs)
        ]

    def reset(
        self,
        seeds: Sequence[int],
        map_ids: Optional[Sequence[int]] = None,
        comp_mode: int = 0,
        n_per_team: int = 10,
        phase_id: float = 2.0,
        ff_weight: float = 1.0,
        opponent: str = "self_play",
    ) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
        obs_list = []
        infos = []
        for i, env in enumerate(self.envs):
            mid = map_ids[i % len(map_ids)] if map_ids is not None else (i % 3)
            ob, info = env.reset(
                seed=seeds[i],
                map_id=mid,
                comp_mode=comp_mode,
                n_per_team=n_per_team,
                phase_id=phase_id,
                ff_weight=ff_weight,
                opponent=opponent,
            )
            obs_list.append(ob)
            infos.append(info)
        return self._stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray, ticks_per_step: int = 6
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, List[Dict[str, object]]]:
        obs_list = []
        rew_list = []
        dones = np.zeros((self.num_envs,), dtype=np.bool_)
        infos = []
        for i, env in enumerate(self.envs):
            ob, rew, done, info = env.step(actions[i], ticks_per_step=ticks_per_step)
            obs_list.append(ob)
            rew_list.append(rew)
            dones[i] = done
            infos.append(info)
        stacked_rew = {
            k: np.stack([r[k] for r in rew_list], axis=0) for k in ("r_win", "r_hp", "r_ff", "r_total")
        }
        return self._stack_obs(obs_list), stacked_rew, dones, infos

    @staticmethod
    def _stack_obs(obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def close(self) -> None:
        for env in self.envs:
            env.close()
