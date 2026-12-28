//! TankVex M3 Versioned C ABI (`cdylib` + `rlib`) RL & Android Bridge.
//! Zero-GC hot path over flat caller-owned buffers; never panics across FFI.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use tank_core::action::{FireMaskReason, TankAction, AIM_TOLERANCE_BRADS};
use tank_core::class_table::{spec_for, TankClass};
use tank_core::event::EventKind;
use tank_core::execution::check_fire_legality;
use tank_core::fixed::{angle_diff_brads, atan2_brads, lut_cos_q15, lut_sin_q15};
use tank_core::map::{
    MapGrid, DEFAULT_MAP_HEIGHT_MM, DEFAULT_MAP_WIDTH_MM, MAX_MAP_SIZE_MM, MIN_MAP_SIZE_MM,
};
use tank_core::observation::{
    build_observation, TankObservation, ALLY_TOKEN_DIM, ENEMY_TOKEN_DIM, GLOBAL_DIM,
    MAX_ALLY_SLOTS, MAX_ENEMY_SLOTS, SELF_DIM, TERRAIN_DIM,
};
use tank_core::physics::step_world;
use tank_core::reward::{hp_delta_reward, FF_SAFETY_CAP, REWARD_ELIM_WIN};
use tank_core::rule_bot::{decide_action, RuleBotPersonality};
use tank_core::state::{WorldState, MAX_TANKS};

#[cfg(target_os = "android")]
mod jni_bridge;

pub const TANK_FFI_ABI_VERSION: u32 = 1;
pub const TANK_OBS_SCHEMA_VERSION: u32 = 13;
pub const TANK_DECISION_INTERVAL_TICKS: u32 = 6;
pub const TANK_MAX_MATCH_TICKS: u32 = 14_400;
pub const TANK_CRITIC_TOKEN_DIM: usize = 20;
pub const TANK_ACTION_DIM: usize = 4;
pub const TANK_ACTION_MASK_DIM: usize = 26;
pub const TANK_EVENT_KIND_COUNT: usize = 14;
pub const TANK_RENDER_STRIDE: usize = 12;
pub const TANK_PROJ_STRIDE: usize = 5;
pub const TANK_EVENT_STRIDE: usize = 4;
pub const TANK_MAX_RENDER_EVENTS: usize = 32;

pub const TANK_OK: i32 = 0;
pub const TANK_ERR_NULL_PTR: i32 = -1;
pub const TANK_ERR_INVALID_ARG: i32 = -2;
pub const TANK_ERR_BUFFER_TOO_SMALL: i32 = -3;
pub const TANK_ERR_PANIC: i32 = -4;
pub const TANK_ERR_MAP_LOAD: i32 = -5;

const MAP_V1_RAW: &str = include_str!("../../../assets/maps/dust_valley_v1.json");
const MAP_VAR1_RAW: &str = include_str!("../../../assets/maps/dust_valley_v1_var1.json");
const MAP_VAR2_RAW: &str = include_str!("../../../assets/maps/dust_valley_v1_var2.json");

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TankAbiLayout {
    pub abi_version: u32,
    pub obs_schema_version: u32,
    pub max_tanks: u32,
    pub decision_interval_ticks: u32,
    pub self_dim: u32,
    pub terrain_dim: u32,
    pub max_ally_slots: u32,
    pub ally_token_dim: u32,
    pub max_enemy_slots: u32,
    pub enemy_token_dim: u32,
    pub global_dim: u32,
    pub critic_token_dim: u32,
    pub action_dim: u32,
    pub action_mask_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TankStepInfo {
    pub tick: u32,
    pub active_tanks: u32,
    pub done: u8,
    pub winner: u8,
    pub team0_alive: u8,
    pub team1_alive: u8,
    pub _pad: u32,
    pub state_hash: u64,
}

#[repr(C)]
pub struct TankObsBuffers {
    pub obs_self: *mut f32,
    pub obs_self_len: usize,
    pub obs_terrain: *mut f32,
    pub obs_terrain_len: usize,
    pub obs_ally: *mut f32,
    pub obs_ally_len: usize,
    pub obs_ally_mask: *mut u8,
    pub obs_ally_mask_len: usize,
    pub obs_enemy: *mut f32,
    pub obs_enemy_len: usize,
    pub obs_enemy_mask: *mut u8,
    pub obs_enemy_mask_len: usize,
    pub obs_global: *mut f32,
    pub obs_global_len: usize,
    pub critic_tokens: *mut f32,
    pub critic_tokens_len: usize,
    pub critic_mask: *mut u8,
    pub critic_mask_len: usize,
    pub action_masks: *mut u8,
    pub action_masks_len: usize,
    pub fire_mask_reasons: *mut u8,
    pub fire_mask_reasons_len: usize,
}

#[repr(C)]
pub struct TankRewardBuffers {
    pub r_win: *mut f32,
    pub r_win_len: usize,
    pub r_hp: *mut f32,
    pub r_hp_len: usize,
    pub r_ff: *mut f32,
    pub r_ff_len: usize,
}

pub struct TankEnvHandle {
    pub(crate) maps: [MapGrid; 4],
    pub(crate) active_map_idx: usize,
    pub(crate) state: WorldState,
    pub(crate) phase_id: f32,
    pub(crate) ff_weight: f32,
    pub(crate) team_init_hp: [i32; 2],
    pub(crate) team_ff_acc: [f32; 2],
    pub(crate) win_awarded: bool,
    pub(crate) obs_scratch: TankObservation,
    pub(crate) actions_scratch: [TankAction; MAX_TANKS],
    pub(crate) event_counts: [u32; TANK_EVENT_KIND_COUNT],
    pub(crate) recent_events: [(u8, i32, i32, u8); TANK_MAX_RENDER_EVENTS],
    pub(crate) recent_event_count: usize,
}

fn fire_reason_to_u8(r: FireMaskReason) -> u8 {
    match r {
        FireMaskReason::Legal => 0,
        FireMaskReason::Reloading => 1,
        FireMaskReason::NoAmmo => 2,
        FireMaskReason::GunDisabled => 3,
        FireMaskReason::AimErrorExceeded => 4,
    }
}

fn select_class(comp_mode: u32, slot: usize) -> TankClass {
    match comp_mode {
        0 => match slot % 3 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            _ => TankClass::Heavy,
        },
        1 => {
            if slot & 1 == 0 {
                TankClass::Light
            } else {
                TankClass::Medium
            }
        }
        2 => {
            if slot & 1 == 0 {
                TankClass::Medium
            } else {
                TankClass::Heavy
            }
        }
        3 => {
            if slot & 1 == 0 {
                TankClass::Light
            } else {
                TankClass::Heavy
            }
        }
        _ => match slot % 4 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            2 => TankClass::Heavy,
            _ => TankClass::Artillery,
        },
    }
}

fn team_hp_sum(state: &WorldState, team: u8) -> i32 {
    let mut sum = 0i32;
    for i in 0..state.active_tanks {
        if state.team[i] == team && state.alive[i] {
            sum += state.hp[i].max(0);
        }
    }
    sum
}

fn team_alive_count(state: &WorldState, team: u8) -> u8 {
    let mut count = 0u8;
    for i in 0..state.active_tanks {
        if state.team[i] == team && state.alive[i] && !state.disabled[i] {
            count = count.saturating_add(1);
        }
    }
    count
}

fn evaluate_match_status(state: &WorldState) -> (u8, u8, u8, u8) {
    let t0 = team_alive_count(state, 0);
    let t1 = team_alive_count(state, 1);
    if t0 == 0 && t1 == 0 {
        return (1, 2, t0, t1);
    }
    if t0 == 0 {
        return (1, 1, t0, t1);
    }
    if t1 == 0 {
        return (1, 0, t0, t1);
    }
    if state.tick >= TANK_MAX_MATCH_TICKS {
        // Elimination-First rule (Core Law #1): timeout without elimination is always a Draw (no chip-and-stall tiebreak)
        return (2, 2, t0, t1);
    }
    (0, 2, t0, t1)
}

fn validate_obs_buffers(out: &TankObsBuffers) -> i32 {
    if out.obs_self.is_null()
        || out.obs_terrain.is_null()
        || out.obs_ally.is_null()
        || out.obs_ally_mask.is_null()
        || out.obs_enemy.is_null()
        || out.obs_enemy_mask.is_null()
        || out.obs_global.is_null()
        || out.critic_tokens.is_null()
        || out.critic_mask.is_null()
        || out.action_masks.is_null()
        || out.fire_mask_reasons.is_null()
    {
        return TANK_ERR_NULL_PTR;
    }

    let req_self = MAX_TANKS * SELF_DIM;
    let req_terrain = MAX_TANKS * TERRAIN_DIM;
    let req_ally = MAX_TANKS * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM;
    let req_ally_mask = MAX_TANKS * MAX_ALLY_SLOTS;
    let req_enemy = MAX_TANKS * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM;
    let req_enemy_mask = MAX_TANKS * MAX_ENEMY_SLOTS;
    let req_global = MAX_TANKS * GLOBAL_DIM;
    let req_critic = MAX_TANKS * TANK_CRITIC_TOKEN_DIM;
    let req_action_masks = MAX_TANKS * TANK_ACTION_MASK_DIM;

    if out.obs_self_len < req_self
        || out.obs_terrain_len < req_terrain
        || out.obs_ally_len < req_ally
        || out.obs_ally_mask_len < req_ally_mask
        || out.obs_enemy_len < req_enemy
        || out.obs_enemy_mask_len < req_enemy_mask
        || out.obs_global_len < req_global
        || out.critic_tokens_len < req_critic
        || out.critic_mask_len < MAX_TANKS
        || out.action_masks_len < req_action_masks
        || out.fire_mask_reasons_len < MAX_TANKS
    {
        return TANK_ERR_BUFFER_TOO_SMALL;
    }
    TANK_OK
}

unsafe fn export_obs_and_masks(env: &mut TankEnvHandle, out: &mut TankObsBuffers) -> i32 {
    let rc = validate_obs_buffers(out);
    if rc != TANK_OK {
        return rc;
    }
    let req_self = MAX_TANKS * SELF_DIM;
    let req_terrain = MAX_TANKS * TERRAIN_DIM;
    let req_ally = MAX_TANKS * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM;
    let req_ally_mask = MAX_TANKS * MAX_ALLY_SLOTS;
    let req_enemy = MAX_TANKS * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM;
    let req_enemy_mask = MAX_TANKS * MAX_ENEMY_SLOTS;
    let req_global = MAX_TANKS * GLOBAL_DIM;
    let req_critic = MAX_TANKS * TANK_CRITIC_TOKEN_DIM;
    let req_action_masks = MAX_TANKS * TANK_ACTION_MASK_DIM;

    let s_self = slice::from_raw_parts_mut(out.obs_self, req_self);
    let s_terrain = slice::from_raw_parts_mut(out.obs_terrain, req_terrain);
    let s_ally = slice::from_raw_parts_mut(out.obs_ally, req_ally);
    let s_ally_mask = slice::from_raw_parts_mut(out.obs_ally_mask, req_ally_mask);
    let s_enemy = slice::from_raw_parts_mut(out.obs_enemy, req_enemy);
    let s_enemy_mask = slice::from_raw_parts_mut(out.obs_enemy_mask, req_enemy_mask);
    let s_global = slice::from_raw_parts_mut(out.obs_global, req_global);
    let s_critic = slice::from_raw_parts_mut(out.critic_tokens, req_critic);
    let s_critic_mask = slice::from_raw_parts_mut(out.critic_mask, MAX_TANKS);
    let s_act_masks = slice::from_raw_parts_mut(out.action_masks, req_action_masks);
    let s_fire_reasons = slice::from_raw_parts_mut(out.fire_mask_reasons, MAX_TANKS);

    s_self.fill(0.0);
    s_terrain.fill(0.0);
    s_ally.fill(0.0);
    s_ally_mask.fill(0);
    s_enemy.fill(0.0);
    s_enemy_mask.fill(0);
    s_global.fill(0.0);
    s_critic.fill(0.0);
    s_critic_mask.fill(0);
    s_act_masks.fill(0);
    s_fire_reasons.fill(0);

    let map = &env.maps[env.active_map_idx];
    let active = env.state.active_tanks.min(MAX_TANKS);

    for i in 0..active {
        build_observation(
            &env.state,
            map,
            i,
            env.phase_id,
            env.ff_weight,
            &mut env.obs_scratch,
        );

        let ob = &env.obs_scratch;
        s_self[i * SELF_DIM..(i + 1) * SELF_DIM].copy_from_slice(&ob.self_vec);
        s_terrain[i * TERRAIN_DIM..(i + 1) * TERRAIN_DIM].copy_from_slice(&ob.terrain_probes);

        let ally_base = i * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM;
        for (s, tok) in ob.ally_tokens.iter().enumerate() {
            let off = ally_base + s * ALLY_TOKEN_DIM;
            s_ally[off..off + ALLY_TOKEN_DIM].copy_from_slice(tok);
        }
        s_ally_mask[i * MAX_ALLY_SLOTS..(i + 1) * MAX_ALLY_SLOTS].copy_from_slice(&ob.ally_mask);

        let enemy_base = i * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM;
        for (s, tok) in ob.enemy_tokens.iter().enumerate() {
            let off = enemy_base + s * ENEMY_TOKEN_DIM;
            s_enemy[off..off + ENEMY_TOKEN_DIM].copy_from_slice(tok);
        }
        s_enemy_mask[i * MAX_ENEMY_SLOTS..(i + 1) * MAX_ENEMY_SLOTS]
            .copy_from_slice(&ob.enemy_mask);

        s_global[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM].copy_from_slice(&ob.global_vec);

        // Centralized Critic token (training-only, never exported to Android actor)
        let spec = spec_for(env.state.class[i]);
        let alive = env.state.alive[i];
        let disabled = env.state.disabled[i];
        s_critic_mask[i] = if alive { 1 } else { 0 };
        let ct = &mut s_critic[i * TANK_CRITIC_TOKEN_DIM..(i + 1) * TANK_CRITIC_TOKEN_DIM];
        ct[0] = env.state.x_mm[i] as f32 / map.width_mm.max(1) as f32;
        ct[1] = env.state.y_mm[i] as f32 / map.height_mm.max(1) as f32;
        ct[2] = lut_cos_q15(env.state.hull_brads[i]) as f32 / 32_768.0;
        ct[3] = lut_sin_q15(env.state.hull_brads[i]) as f32 / 32_768.0;
        ct[4] = lut_cos_q15(env.state.turret_brads[i]) as f32 / 32_768.0;
        ct[5] = lut_sin_q15(env.state.turret_brads[i]) as f32 / 32_768.0;
        ct[6] = env.state.speed_mm_s[i] as f32 / spec.max_speed_mm_s.max(1) as f32;
        ct[7] = env.state.hp[i] as f32 / (spec.crew_max as i32).max(1) as f32;
        ct[8] = env.state.ammo[i] as f32 / spec.ammo_max.max(1) as f32;
        ct[9] = env.state.reload_ticks[i] as f32 / spec.reload_ticks.max(1) as f32;
        ct[10] = if alive { 1.0 } else { 0.0 };
        ct[11] = if disabled { 1.0 } else { 0.0 };
        ct[12] = if env.state.track_disabled(i) {
            1.0
        } else {
            0.0
        };
        ct[13] = if env.state.gun_disabled(i) { 1.0 } else { 0.0 };
        ct[14] = (env.state.team[i] & 1) as f32;
        let ci = env.state.class[i] as usize;
        if ci < 4 {
            ct[15 + ci] = 1.0;
        }
        ct[19] = (env.state.stuck_ticks[i] as f32 / 45.0).min(1.0);

        // Action masks (26 bytes: move_dir[9] + speed[3] + target[12] + fire[2])
        let am = &mut s_act_masks[i * TANK_ACTION_MASK_DIM..(i + 1) * TANK_ACTION_MASK_DIM];
        let can_act = alive && !disabled;
        let can_move = can_act && !env.state.track_disabled(i);
        let move_flag = if can_move { 1 } else { 0 };
        am[..8].fill(move_flag);
        am[8] = 1; // Stop is always legal
        am[9] = 1; // 35% speed is always legal as fallback
        am[10] = move_flag;
        am[11] = move_flag;
        for (dst, &m) in am[12..12 + MAX_ENEMY_SLOTS]
            .iter_mut()
            .zip(ob.enemy_mask.iter())
        {
            *dst = if can_act && m == 1 { 1 } else { 0 };
        }
        am[22] = if can_act { 1 } else { 0 }; // Scan Front
        am[23] = 1; // Hold Turret is always legal

        // Fire legality (synced with Batch A #3: requires valid fog-safe target + real aim_error)
        let my_team = env.state.team[i] as usize;
        let mut min_aim_err = i32::MAX;
        for e in 0..active {
            if env.state.team[e] as usize == my_team {
                continue;
            }
            let vis = env.state.enemy_visible[my_team][e] && env.state.alive[e];
            let remembered = env.state.enemy_known[my_team][e]
                && env.state.enemy_last_alive[my_team][e]
                && env.state.enemy_memory_age[my_team][e] <= 150;
            if !vis && !remembered {
                continue;
            }
            let (tx, ty) = if vis {
                (env.state.x_mm[e], env.state.y_mm[e])
            } else {
                (
                    env.state.enemy_last_x_mm[my_team][e],
                    env.state.enemy_last_y_mm[my_team][e],
                )
            };
            let desired = atan2_brads(
                (ty - env.state.y_mm[i]) as i64,
                (tx - env.state.x_mm[i]) as i64,
            );
            let err = angle_diff_brads(desired, env.state.turret_brads[i]).abs();
            if err < min_aim_err {
                min_aim_err = err;
            }
        }
        let has_valid_target = min_aim_err != i32::MAX;
        let effective_aim_err = if has_valid_target {
            min_aim_err
        } else {
            AIM_TOLERANCE_BRADS + 1
        };
        let reason = check_fire_legality(&env.state, i, effective_aim_err);
        s_fire_reasons[i] = fire_reason_to_u8(reason);
        am[24] = 1; // Hold fire is always legal
        am[25] = if can_act && has_valid_target && reason == FireMaskReason::Legal {
            1
        } else {
            0
        };
    }

    TANK_OK
}

/// Writes the versioned ABI and observation layout constants into `out_layout`.
///
/// # Safety
/// `out_layout` must be a valid, aligned, non-null pointer to writable `TankAbiLayout`.
#[no_mangle]
pub unsafe extern "C" fn tank_ffi_get_layout(out_layout: *mut TankAbiLayout) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_layout.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        *out_layout = TankAbiLayout {
            abi_version: TANK_FFI_ABI_VERSION,
            obs_schema_version: TANK_OBS_SCHEMA_VERSION,
            max_tanks: MAX_TANKS as u32,
            decision_interval_ticks: TANK_DECISION_INTERVAL_TICKS,
            self_dim: SELF_DIM as u32,
            terrain_dim: TERRAIN_DIM as u32,
            max_ally_slots: MAX_ALLY_SLOTS as u32,
            ally_token_dim: ALLY_TOKEN_DIM as u32,
            max_enemy_slots: MAX_ENEMY_SLOTS as u32,
            enemy_token_dim: ENEMY_TOKEN_DIM as u32,
            global_dim: GLOBAL_DIM as u32,
            critic_token_dim: TANK_CRITIC_TOKEN_DIM as u32,
            action_dim: TANK_ACTION_DIM as u32,
            action_mask_dim: TANK_ACTION_MASK_DIM as u32,
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Creates an opaque `TankEnvHandle` with all 3 validated Map v1 grids preloaded.
///
/// # Safety
/// `out_handle` must be a valid, aligned, non-null pointer to receive the opaque handle.
#[no_mangle]
pub unsafe extern "C" fn tank_env_create(map_id: u32, out_handle: *mut *mut TankEnvHandle) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_handle.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if map_id > 3 {
            return TANK_ERR_INVALID_ARG;
        }
        let m0 = match MapGrid::from_json_str(MAP_V1_RAW) {
            Ok(m) => m,
            Err(_) => return TANK_ERR_MAP_LOAD,
        };
        let m1 = match MapGrid::from_json_str(MAP_VAR1_RAW) {
            Ok(m) => m,
            Err(_) => return TANK_ERR_MAP_LOAD,
        };
        let m2 = match MapGrid::from_json_str(MAP_VAR2_RAW) {
            Ok(m) => m,
            Err(_) => return TANK_ERR_MAP_LOAD,
        };
        let m3 = MapGrid::generate_procedural(0, DEFAULT_MAP_WIDTH_MM, DEFAULT_MAP_HEIGHT_MM);
        let handle = Box::new(TankEnvHandle {
            maps: [m0, m1, m2, m3],
            active_map_idx: map_id as usize,
            state: WorldState::new(0),
            phase_id: 2.0,
            ff_weight: 1.0,
            team_init_hp: [1, 1],
            team_ff_acc: [0.0, 0.0],
            win_awarded: false,
            obs_scratch: TankObservation::default(),
            actions_scratch: [TankAction::default(); MAX_TANKS],
            event_counts: [0; TANK_EVENT_KIND_COUNT],
            recent_events: [(0, 0, 0, 0); TANK_MAX_RENDER_EVENTS],
            recent_event_count: 0,
        });
        *out_handle = Box::into_raw(handle);
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Destroys a `TankEnvHandle` created by `tank_env_create`.
///
/// # Safety
/// `handle` must be a non-null pointer previously returned by `tank_env_create` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn tank_env_destroy(handle: *mut TankEnvHandle) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        drop(Box::from_raw(handle));
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Resets the environment deterministically and fills caller-owned flat observation buffers.
///
/// # Safety
/// `handle`, `out_obs`, `out_info`, and all buffer pointers inside `out_obs` must be valid.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tank_env_reset(
    handle: *mut TankEnvHandle,
    seed: u64,
    map_id: u32,
    comp_mode: u32,
    n_per_team: u32,
    phase_id: f32,
    ff_weight: f32,
    out_obs: *mut TankObsBuffers,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_obs.is_null() || out_info.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if map_id > 3 || n_per_team == 0 || (n_per_team as usize) > (MAX_TANKS / 2) {
            return TANK_ERR_INVALID_ARG;
        }
        let pre_rc = validate_obs_buffers(&*out_obs);
        if pre_rc != TANK_OK {
            return pre_rc;
        }
        let env = &mut *handle;
        env.active_map_idx = map_id as usize;
        if map_id == 3 {
            env.maps[3] =
                MapGrid::generate_procedural(seed, DEFAULT_MAP_WIDTH_MM, DEFAULT_MAP_HEIGHT_MM);
        }
        env.phase_id = phase_id;
        env.ff_weight = ff_weight.clamp(0.0, 1.0);
        env.team_ff_acc = [0.0, 0.0];
        env.win_awarded = false;
        env.event_counts = [0; TANK_EVENT_KIND_COUNT];
        env.recent_event_count = 0;

        let mut state = WorldState::new(seed);
        env.maps[env.active_map_idx].spawn_teams(&mut state, n_per_team as usize, |i| {
            select_class(comp_mode, i)
        });
        env.team_init_hp = [team_hp_sum(&state, 0).max(1), team_hp_sum(&state, 1).max(1)];
        env.state = state;

        let rc = export_obs_and_masks(env, &mut *out_obs);
        if rc != TANK_OK {
            return rc;
        }
        let (done, winner, t0, t1) = evaluate_match_status(&env.state);
        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: env.state.active_tanks as u32,
            done,
            winner,
            team0_alive: t0,
            team1_alive: t1,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Steps the simulation by `ticks_per_step` ticks and exports flat obs, masks, rewards, and info.
///
/// # Safety
/// All pointers and nested buffer pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn tank_env_step(
    handle: *mut TankEnvHandle,
    actions_u8: *const u8,
    actions_len: usize,
    ticks_per_step: u32,
    out_obs: *mut TankObsBuffers,
    out_rewards: *mut TankRewardBuffers,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || actions_u8.is_null()
            || out_obs.is_null()
            || out_rewards.is_null()
            || out_info.is_null()
        {
            return TANK_ERR_NULL_PTR;
        }
        if ticks_per_step == 0 || ticks_per_step > 60 {
            return TANK_ERR_INVALID_ARG;
        }
        let pre_rc = validate_obs_buffers(&*out_obs);
        if pre_rc != TANK_OK {
            return pre_rc;
        }
        let env = &mut *handle;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if actions_len < active * TANK_ACTION_DIM {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }

        let rew = &mut *out_rewards;
        if rew.r_win.is_null() || rew.r_hp.is_null() || rew.r_ff.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if rew.r_win_len < MAX_TANKS || rew.r_hp_len < MAX_TANKS || rew.r_ff_len < MAX_TANKS {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }

        let act_bytes = slice::from_raw_parts(actions_u8, actions_len);
        for (i, dst) in env.actions_scratch[..active].iter_mut().enumerate() {
            let base = i * TANK_ACTION_DIM;
            *dst = TankAction {
                move_dir: act_bytes[base].min(8),
                speed_level: act_bytes[base + 1].min(2),
                target_slot: act_bytes[base + 2].min(11),
                fire_cmd: act_bytes[base + 3].min(1),
            };
        }

        let hp_before = [team_hp_sum(&env.state, 0), team_hp_sum(&env.state, 1)];
        let mut ff_events_team = [0u32; 2];

        if evaluate_match_status(&env.state).0 == 0 {
            for _ in 0..ticks_per_step {
                let map = &env.maps[env.active_map_idx];
                step_world(&mut env.state, map, &env.actions_scratch[..active]);
                for ev in env.state.events.as_slice() {
                    let ek = ev.kind as usize;
                    if ek < TANK_EVENT_KIND_COUNT {
                        env.event_counts[ek] = env.event_counts[ek].saturating_add(1);
                    }
                    if ev.kind == EventKind::FriendlyFire {
                        let aid = ev.actor_id as usize;
                        if aid < active {
                            let t = (env.state.team[aid] & 1) as usize;
                            ff_events_team[t] = ff_events_team[t].saturating_add(1);
                        }
                    }
                }
                if evaluate_match_status(&env.state).0 != 0 {
                    break;
                }
            }
        }

        let hp_after = [team_hp_sum(&env.state, 0), team_hp_sum(&env.state, 1)];
        let lost0 = (hp_before[0] - hp_after[0]).max(0);
        let lost1 = (hp_before[1] - hp_after[1]).max(0);

        let r_hp_t0 = hp_delta_reward(lost1, lost0, env.team_init_hp[0]);
        let r_hp_t1 = hp_delta_reward(lost0, lost1, env.team_init_hp[1]);

        // Friendly-fire penalty strictly capped at FF_SAFETY_CAP per team per episode
        let mut r_ff_team = [0.0f32; 2];
        for t in 0..2 {
            if ff_events_team[t] > 0 && env.ff_weight > 0.0 {
                let raw_pen = (ff_events_team[t] as f32) * 0.03 * env.ff_weight;
                let rem_cap = (FF_SAFETY_CAP - env.team_ff_acc[t]).max(0.0);
                let applied = raw_pen.min(rem_cap);
                env.team_ff_acc[t] += applied;
                r_ff_team[t] = -applied;
            }
        }

        let (done, winner, t0_alive, t1_alive) = evaluate_match_status(&env.state);
        let mut r_win_team = [0.0f32; 2];
        if done != 0 && !env.win_awarded {
            env.win_awarded = true;
            if done == 1 {
                if winner == 0 {
                    r_win_team = [REWARD_ELIM_WIN, -REWARD_ELIM_WIN];
                } else if winner == 1 {
                    r_win_team = [-REWARD_ELIM_WIN, REWARD_ELIM_WIN];
                }
            }
        }

        let s_r_win = slice::from_raw_parts_mut(rew.r_win, MAX_TANKS);
        let s_r_hp = slice::from_raw_parts_mut(rew.r_hp, MAX_TANKS);
        let s_r_ff = slice::from_raw_parts_mut(rew.r_ff, MAX_TANKS);
        s_r_win.fill(0.0);
        s_r_hp.fill(0.0);
        s_r_ff.fill(0.0);

        for i in 0..active {
            let t = (env.state.team[i] & 1) as usize;
            s_r_win[i] = r_win_team[t];
            s_r_hp[i] = if t == 0 { r_hp_t0 } else { r_hp_t1 };
            s_r_ff[i] = r_ff_team[t];
        }

        let rc = export_obs_and_masks(env, &mut *out_obs);
        if rc != TANK_OK {
            return rc;
        }

        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: env.state.active_tanks as u32,
            done,
            winner,
            team0_alive: t0_alive,
            team1_alive: t1_alive,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Computes baseline RuleBot actions for all active tanks into `out_actions_u8`.
///
/// # Safety
/// `handle` and `out_actions_u8` must be valid pointers for `out_actions_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn tank_env_rule_bot_actions(
    handle: *const TankEnvHandle,
    personality_mode: u32,
    out_actions_u8: *mut u8,
    out_actions_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_actions_u8.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        let env = &*handle;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if out_actions_len < active * TANK_ACTION_DIM {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }
        let map = &env.maps[env.active_map_idx];
        let out = slice::from_raw_parts_mut(out_actions_u8, out_actions_len);
        for i in 0..active {
            let p = match personality_mode {
                0 => RuleBotPersonality::ALL[(i / 2) % 4],
                1 => RuleBotPersonality::Brawler,
                2 => RuleBotPersonality::Flanker,
                3 => RuleBotPersonality::Defensive,
                _ => RuleBotPersonality::SniperOverwatch,
            };
            let act = decide_action(&env.state, map, i, p);
            let base = i * TANK_ACTION_DIM;
            out[base] = act.move_dir;
            out[base + 1] = act.speed_level;
            out[base + 2] = act.target_slot;
            out[base + 3] = act.fire_cmd;
        }
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Exports the canonical 64-bit FNV-1a state hash for the current world state.
///
/// # Safety
/// `handle` and `out_hash` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn tank_env_state_hash(
    handle: *const TankEnvHandle,
    out_hash: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_hash.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        let env = &*handle;
        *out_hash = env.state.state_hash();
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Reads cumulative per-episode `EventKind` counters (`0..14`) into `out_counts`.
///
/// # Safety
/// `handle` and `out_counts` must be valid pointers with `out_len >= TANK_EVENT_KIND_COUNT`.
#[no_mangle]
pub unsafe extern "C" fn tank_env_get_event_counts(
    handle: *const TankEnvHandle,
    out_counts: *mut u32,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_counts.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if out_len < TANK_EVENT_KIND_COUNT {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }
        let env = &*handle;
        let dst = slice::from_raw_parts_mut(out_counts, TANK_EVENT_KIND_COUNT);
        dst.copy_from_slice(&env.event_counts);
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

fn record_render_events(env: &mut TankEnvHandle) {
    for ev in env.state.events.as_slice() {
        let ek = ev.kind as usize;
        if ek < TANK_EVENT_KIND_COUNT {
            env.event_counts[ek] = env.event_counts[ek].saturating_add(1);
        }
        let interesting = matches!(
            ev.kind,
            EventKind::Ricochet
                | EventKind::NonPenetration
                | EventKind::Penetration
                | EventKind::FlankHit
                | EventKind::TankDestroyed
                | EventKind::AmmoRackDetonation
                | EventKind::FireStart
                | EventKind::FireBurnout
                | EventKind::CrewKo
        );
        if interesting && env.recent_event_count < TANK_MAX_RENDER_EVENTS {
            let tid = ev.target_id as usize;
            if tid < env.state.active_tanks {
                env.recent_events[env.recent_event_count] = (
                    ev.kind as u8,
                    env.state.x_mm[tid],
                    env.state.y_mm[tid],
                    ev.target_id,
                );
                env.recent_event_count += 1;
            }
        }
    }
}

/// Returns active map dimensions (`width_mm`, `height_mm`, `grid_w`, `grid_h`).
///
/// # Safety
/// All pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn tank_env_get_map_info(
    handle: *const TankEnvHandle,
    out_width_mm: *mut i32,
    out_height_mm: *mut i32,
    out_grid_w: *mut u32,
    out_grid_h: *mut u32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || out_width_mm.is_null()
            || out_height_mm.is_null()
            || out_grid_w.is_null()
            || out_grid_h.is_null()
        {
            return TANK_ERR_NULL_PTR;
        }
        let map = &(*handle).maps[(*handle).active_map_idx];
        *out_width_mm = map.width_mm;
        *out_height_mm = map.height_mm;
        *out_grid_w = map.grid_w as u32;
        *out_grid_h = map.grid_h as u32;
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Copies the active map's terrain cell bitmask bytes into `out_cells`.
///
/// # Safety
/// `handle` and `out_cells` must be valid pointers with `out_len >= grid_w * grid_h`.
#[no_mangle]
pub unsafe extern "C" fn tank_env_copy_map_cells(
    handle: *const TankEnvHandle,
    out_cells: *mut u8,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_cells.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        let map = &(*handle).maps[(*handle).active_map_idx];
        if out_len < map.cells.len() {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }
        let dst = slice::from_raw_parts_mut(out_cells, map.cells.len());
        dst.copy_from_slice(&map.cells);
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Paints or clears a circular terrain brush directly on the active `MapGrid` (Zero-GC).
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn tank_env_paint_circle(
    handle: *mut TankEnvHandle,
    cx_mm: i32,
    cy_mm: i32,
    radius_mm: i32,
    flag: u8,
    clear: u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        let env = &mut *handle;
        let idx = env.active_map_idx;
        env.maps[idx].paint_circle_mm(cx_mm, cy_mm, radius_mm, flag, clear != 0);
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Advances the sandbox simulation by `ticks` 30 Hz ticks using built-in 5 Hz RuleBot AI.
///
/// # Safety
/// `handle` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn tank_env_step_sandbox(
    handle: *mut TankEnvHandle,
    ticks: u32,
    personality_mode: u32,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_info.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if ticks == 0 || ticks > 60 {
            return TANK_ERR_INVALID_ARG;
        }
        let env = &mut *handle;
        env.recent_event_count = 0;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if evaluate_match_status(&env.state).0 == 0 {
            for _ in 0..ticks {
                if env.state.tick.is_multiple_of(TANK_DECISION_INTERVAL_TICKS) {
                    let map = &env.maps[env.active_map_idx];
                    for i in 0..active {
                        let p = match personality_mode {
                            0 => RuleBotPersonality::ALL[(i / 2) % 4],
                            1 => RuleBotPersonality::Brawler,
                            2 => RuleBotPersonality::Flanker,
                            3 => RuleBotPersonality::Defensive,
                            _ => RuleBotPersonality::SniperOverwatch,
                        };
                        env.actions_scratch[i] = decide_action(&env.state, map, i, p);
                    }
                }
                let map = &env.maps[env.active_map_idx];
                step_world(&mut env.state, map, &env.actions_scratch[..active]);
                record_render_events(env);
                if evaluate_match_status(&env.state).0 != 0 {
                    break;
                }
            }
        }
        let (done, winner, t0, t1) = evaluate_match_status(&env.state);
        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: env.state.active_tanks as u32,
            done,
            winner,
            team0_alive: t0,
            team1_alive: t1,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Exports flat Zero-GC render state for tanks, active projectiles, and recent combat events.
///
/// # Safety
/// All pointers must be valid and sized for `MAX_TANKS * TANK_RENDER_STRIDE`,
/// `MAX_PROJECTILES * TANK_PROJ_STRIDE`, and `TANK_MAX_RENDER_EVENTS * TANK_EVENT_STRIDE`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tank_env_get_render_state(
    handle: *const TankEnvHandle,
    out_tanks: *mut f32,
    out_tanks_len: usize,
    out_projs: *mut f32,
    out_projs_len: usize,
    out_proj_count: *mut u32,
    out_events: *mut f32,
    out_events_len: usize,
    out_event_count: *mut u32,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || out_tanks.is_null()
            || out_projs.is_null()
            || out_proj_count.is_null()
            || out_events.is_null()
            || out_event_count.is_null()
            || out_info.is_null()
        {
            return TANK_ERR_NULL_PTR;
        }
        let env = &*handle;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if out_tanks_len < active * TANK_RENDER_STRIDE {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }
        let brads_to_rad = core::f32::consts::TAU / 65_536.0;
        let t_dst = slice::from_raw_parts_mut(out_tanks, active * TANK_RENDER_STRIDE);
        for i in 0..active {
            let base = i * TANK_RENDER_STRIDE;
            t_dst[base] = env.state.x_mm[i] as f32;
            t_dst[base + 1] = env.state.y_mm[i] as f32;
            t_dst[base + 2] = (env.state.hull_brads[i] as f32) * brads_to_rad;
            t_dst[base + 3] = (env.state.turret_brads[i] as f32) * brads_to_rad;
            t_dst[base + 4] = (env.state.team[i] & 1) as f32;
            t_dst[base + 5] = if env.state.alive[i] { 1.0 } else { 0.0 };
            t_dst[base + 6] = if env.state.disabled[i] { 1.0 } else { 0.0 };
            t_dst[base + 7] = (env.state.class[i] as u8) as f32;
            t_dst[base + 8] = env.state.speed_mm_s[i] as f32;
            t_dst[base + 9] = if env.state.fired_this_tick[i] {
                1.0
            } else {
                0.0
            };
            t_dst[base + 10] = (env.state.fire_ticks[i] + env.state.burnout_ticks[i]) as f32;
            t_dst[base + 11] = env.state.hp[i] as f32;
        }

        let max_projs = out_projs_len / TANK_PROJ_STRIDE;
        let p_dst = slice::from_raw_parts_mut(out_projs, max_projs * TANK_PROJ_STRIDE);
        let mut p_cnt = 0usize;
        for p in &env.state.projectiles {
            if !p.active || p_cnt >= max_projs {
                continue;
            }
            let base = p_cnt * TANK_PROJ_STRIDE;
            p_dst[base] = (p.x_um / 1_000) as f32;
            p_dst[base + 1] = (p.y_um / 1_000) as f32;
            p_dst[base + 2] = (p.heading_brads as f32) * brads_to_rad;
            p_dst[base + 3] = (p.team & 1) as f32;
            p_dst[base + 4] = (p.class as u8) as f32;
            p_cnt += 1;
        }
        *out_proj_count = p_cnt as u32;

        let max_ev = (out_events_len / TANK_EVENT_STRIDE).min(env.recent_event_count);
        let e_dst = slice::from_raw_parts_mut(out_events, max_ev * TANK_EVENT_STRIDE);
        for (i, &(kind, ex, ey, tid)) in env.recent_events.iter().enumerate().take(max_ev) {
            let base = i * TANK_EVENT_STRIDE;
            e_dst[base] = kind as f32;
            e_dst[base + 1] = ex as f32;
            e_dst[base + 2] = ey as f32;
            e_dst[base + 3] = tid as f32;
        }
        *out_event_count = max_ev as u32;

        let (done, winner, t0, t1) = evaluate_match_status(&env.state);
        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: active as u32,
            done,
            winner,
            team0_alive: t0,
            team1_alive: t1,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Resets the sandbox environment with a custom square map size (`1000m..=5000m`) for procedural maps (`map_id = 3`).
///
/// # Safety
/// `handle` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn tank_env_reset_sized(
    handle: *mut TankEnvHandle,
    seed: u64,
    map_id: u32,
    map_size_mm: i32,
    comp_mode: u32,
    n_per_team: u32,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_info.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if map_id > 3 || n_per_team == 0 || (n_per_team as usize) * 2 > MAX_TANKS {
            return TANK_ERR_INVALID_ARG;
        }
        let env = &mut *handle;
        env.active_map_idx = map_id as usize;
        if map_id == 3 {
            let clamped = map_size_mm.clamp(MIN_MAP_SIZE_MM, MAX_MAP_SIZE_MM);
            env.maps[3] = MapGrid::generate_procedural(seed, clamped, clamped);
        }
        env.event_counts.fill(0);
        env.recent_event_count = 0;
        env.win_awarded = false;
        let mut state = WorldState::new(seed);
        env.maps[env.active_map_idx].spawn_teams(&mut state, n_per_team as usize, |i| {
            select_class(comp_mode, i)
        });
        env.team_init_hp = [team_hp_sum(&state, 0).max(1), team_hp_sum(&state, 1).max(1)];
        env.team_ff_acc = [0.0, 0.0];
        env.state = state;

        let (done, winner, t0, t1) = evaluate_match_status(&env.state);
        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: env.state.active_tanks as u32,
            done,
            winner,
            team0_alive: t0,
            team1_alive: t1,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Exports compact actor observations (`0..active_tanks`) with float masks ready for batched ONNX inference.
///
/// # Safety
/// All pointers must be valid non-null pointers sized for `active_tanks` entries.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tank_env_get_actor_obs(
    handle: *mut TankEnvHandle,
    out_self: *mut f32,
    out_self_len: usize,
    out_terrain: *mut f32,
    out_terrain_len: usize,
    out_ally: *mut f32,
    out_ally_len: usize,
    out_ally_mask: *mut f32,
    out_ally_mask_len: usize,
    out_enemy: *mut f32,
    out_enemy_len: usize,
    out_enemy_mask: *mut f32,
    out_enemy_mask_len: usize,
    out_global: *mut f32,
    out_global_len: usize,
    out_action_masks: *mut u8,
    out_action_masks_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || out_self.is_null()
            || out_terrain.is_null()
            || out_ally.is_null()
            || out_ally_mask.is_null()
            || out_enemy.is_null()
            || out_enemy_mask.is_null()
            || out_global.is_null()
            || out_action_masks.is_null()
        {
            return TANK_ERR_NULL_PTR;
        }
        let env = &mut *handle;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if out_self_len < active * SELF_DIM
            || out_terrain_len < active * TERRAIN_DIM
            || out_ally_len < active * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM
            || out_ally_mask_len < active * MAX_ALLY_SLOTS
            || out_enemy_len < active * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM
            || out_enemy_mask_len < active * MAX_ENEMY_SLOTS
            || out_global_len < active * GLOBAL_DIM
            || out_action_masks_len < active * TANK_ACTION_MASK_DIM
        {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }

        let s_self = slice::from_raw_parts_mut(out_self, active * SELF_DIM);
        let s_terrain = slice::from_raw_parts_mut(out_terrain, active * TERRAIN_DIM);
        let s_ally = slice::from_raw_parts_mut(out_ally, active * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM);
        let s_ally_mask = slice::from_raw_parts_mut(out_ally_mask, active * MAX_ALLY_SLOTS);
        let s_enemy =
            slice::from_raw_parts_mut(out_enemy, active * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM);
        let s_enemy_mask = slice::from_raw_parts_mut(out_enemy_mask, active * MAX_ENEMY_SLOTS);
        let s_global = slice::from_raw_parts_mut(out_global, active * GLOBAL_DIM);
        let s_act_masks =
            slice::from_raw_parts_mut(out_action_masks, active * TANK_ACTION_MASK_DIM);

        let map = &env.maps[env.active_map_idx];
        for i in 0..active {
            build_observation(
                &env.state,
                map,
                i,
                env.phase_id,
                env.ff_weight,
                &mut env.obs_scratch,
            );
            let ob = &env.obs_scratch;
            s_self[i * SELF_DIM..(i + 1) * SELF_DIM].copy_from_slice(&ob.self_vec);
            s_terrain[i * TERRAIN_DIM..(i + 1) * TERRAIN_DIM].copy_from_slice(&ob.terrain_probes);

            let ally_base = i * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM;
            for (s, tok) in ob.ally_tokens.iter().enumerate() {
                let off = ally_base + s * ALLY_TOKEN_DIM;
                s_ally[off..off + ALLY_TOKEN_DIM].copy_from_slice(tok);
            }
            let am_base = i * MAX_ALLY_SLOTS;
            for (s, &m) in ob.ally_mask.iter().enumerate() {
                s_ally_mask[am_base + s] = if m != 0 { 1.0 } else { 0.0 };
            }

            let enemy_base = i * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM;
            for (s, tok) in ob.enemy_tokens.iter().enumerate() {
                let off = enemy_base + s * ENEMY_TOKEN_DIM;
                s_enemy[off..off + ENEMY_TOKEN_DIM].copy_from_slice(tok);
            }
            let em_base = i * MAX_ENEMY_SLOTS;
            for (s, &m) in ob.enemy_mask.iter().enumerate() {
                s_enemy_mask[em_base + s] = if m != 0 { 1.0 } else { 0.0 };
            }

            s_global[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM].copy_from_slice(&ob.global_vec);

            // Action masks (26 bytes: move_dir[9] + speed[3] + target[12] + fire[2])
            let am = &mut s_act_masks[i * TANK_ACTION_MASK_DIM..(i + 1) * TANK_ACTION_MASK_DIM];
            let alive = env.state.alive[i];
            let disabled = env.state.disabled[i];
            let can_act = alive && !disabled;
            let can_move = can_act && !env.state.track_disabled(i);
            let move_flag = if can_move { 1 } else { 0 };
            am[..8].fill(move_flag);
            am[8] = 1;
            am[9] = 1;
            am[10] = move_flag;
            am[11] = move_flag;
            for (dst, &m) in am[12..12 + MAX_ENEMY_SLOTS]
                .iter_mut()
                .zip(ob.enemy_mask.iter())
            {
                *dst = if can_act && m == 1 { 1 } else { 0 };
            }
            am[22] = if can_act { 1 } else { 0 };
            am[23] = 1;

            let my_team = env.state.team[i] as usize;
            let mut min_aim_err = i32::MAX;
            for e in 0..active {
                if env.state.team[e] as usize == my_team {
                    continue;
                }
                let vis = env.state.enemy_visible[my_team][e] && env.state.alive[e];
                let remembered = env.state.enemy_known[my_team][e]
                    && env.state.enemy_last_alive[my_team][e]
                    && env.state.enemy_memory_age[my_team][e] <= 150;
                if !vis && !remembered {
                    continue;
                }
                let (tx, ty) = if vis {
                    (env.state.x_mm[e], env.state.y_mm[e])
                } else {
                    (
                        env.state.enemy_last_x_mm[my_team][e],
                        env.state.enemy_last_y_mm[my_team][e],
                    )
                };
                let desired = atan2_brads(
                    (ty - env.state.y_mm[i]) as i64,
                    (tx - env.state.x_mm[i]) as i64,
                );
                let err = angle_diff_brads(desired, env.state.turret_brads[i]).abs();
                if err < min_aim_err {
                    min_aim_err = err;
                }
            }
            let has_valid_target = min_aim_err != i32::MAX;
            let effective_aim_err = if has_valid_target {
                min_aim_err
            } else {
                AIM_TOLERANCE_BRADS + 1
            };
            let reason = check_fire_legality(&env.state, i, effective_aim_err);
            am[24] = 1;
            am[25] = if can_act && has_valid_target && reason == FireMaskReason::Legal {
                1
            } else {
                0
            };
        }
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}

/// Advances the sandbox simulation by `ticks` 30 Hz ticks using externally supplied actions (e.g., ONNX NN).
///
/// # Safety
/// `handle`, `actions_u8`, and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn tank_env_step_sandbox_actions(
    handle: *mut TankEnvHandle,
    actions_u8: *const u8,
    actions_len: usize,
    ticks: u32,
    out_info: *mut TankStepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || actions_u8.is_null() || out_info.is_null() {
            return TANK_ERR_NULL_PTR;
        }
        if ticks == 0 || ticks > 60 {
            return TANK_ERR_INVALID_ARG;
        }
        let env = &mut *handle;
        let active = env.state.active_tanks.min(MAX_TANKS);
        if actions_len < active * TANK_ACTION_DIM {
            return TANK_ERR_BUFFER_TOO_SMALL;
        }
        let raw = slice::from_raw_parts(actions_u8, active * TANK_ACTION_DIM);
        for (i, dst) in env.actions_scratch.iter_mut().enumerate().take(active) {
            let base = i * TANK_ACTION_DIM;
            *dst = TankAction {
                move_dir: raw[base].min(8),
                speed_level: raw[base + 1].min(2),
                target_slot: raw[base + 2].min(11),
                fire_cmd: raw[base + 3].min(1),
            };
        }
        env.recent_event_count = 0;
        if evaluate_match_status(&env.state).0 == 0 {
            for _ in 0..ticks {
                let map = &env.maps[env.active_map_idx];
                step_world(&mut env.state, map, &env.actions_scratch[..active]);
                record_render_events(env);
                if evaluate_match_status(&env.state).0 != 0 {
                    break;
                }
            }
        }
        let (done, winner, t0, t1) = evaluate_match_status(&env.state);
        *out_info = TankStepInfo {
            tick: env.state.tick,
            active_tanks: env.state.active_tanks as u32,
            done,
            winner,
            team0_alive: t0,
            team1_alive: t1,
            _pad: 0,
            state_hash: env.state.state_hash(),
        };
        TANK_OK
    }))
    .unwrap_or(TANK_ERR_PANIC)
}
