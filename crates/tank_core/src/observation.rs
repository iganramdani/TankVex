//! Observation Schema v1.1 & Zero-GC egocentric observation builder (zero omniscient leak).
//! Dimensions: Self 24, Terrain 16, Ally 9x15, Enemy 10x17, Global 7.

use crate::class_table::spec_for;
use crate::fixed::{angle_diff_brads, lut_cos_q15, lut_sin_q15};
use crate::los::distance_mm;
use crate::map::{MapGrid, CELL_SIZE_MM};
use crate::state::WorldState;

pub const SELF_DIM: usize = 24;
pub const TERRAIN_DIM: usize = 16;
pub const MAX_ALLY_SLOTS: usize = 9;
pub const ALLY_TOKEN_DIM: usize = 15;
pub const MAX_ENEMY_SLOTS: usize = 10;
pub const ENEMY_TOKEN_DIM: usize = 17;
pub const GLOBAL_DIM: usize = 7;

#[derive(Clone, Debug)]
pub struct TankObservation {
    pub self_vec: [f32; SELF_DIM],
    pub terrain_probes: [f32; TERRAIN_DIM],
    pub ally_tokens: [[f32; ALLY_TOKEN_DIM]; MAX_ALLY_SLOTS],
    pub ally_mask: [u8; MAX_ALLY_SLOTS],
    pub enemy_tokens: [[f32; ENEMY_TOKEN_DIM]; MAX_ENEMY_SLOTS],
    pub enemy_mask: [u8; MAX_ENEMY_SLOTS],
    pub global_vec: [f32; GLOBAL_DIM],
}

impl Default for TankObservation {
    fn default() -> Self {
        Self {
            self_vec: [0.0; SELF_DIM],
            terrain_probes: [0.0; TERRAIN_DIM],
            ally_tokens: [[0.0; ALLY_TOKEN_DIM]; MAX_ALLY_SLOTS],
            ally_mask: [0; MAX_ALLY_SLOTS],
            enemy_tokens: [[0.0; ENEMY_TOKEN_DIM]; MAX_ENEMY_SLOTS],
            enemy_mask: [0; MAX_ENEMY_SLOTS],
            global_vec: [0.0; GLOBAL_DIM],
        }
    }
}

/// Zero-GC deterministic Top-K ally selector (up to `MAX_ALLY_SLOTS`).
/// Priority: `(alive && !disabled) < (alive && disabled) < dead`,
/// tie-broken by ascending `distance_mm`, then ascending `tank_id`.
pub fn select_top_k_allies(state: &WorldState, tank_id: usize) -> ([usize; MAX_ALLY_SLOTS], usize) {
    let mut ids = [0usize; MAX_ALLY_SLOTS];
    if tank_id >= state.active_tanks {
        return (ids, 0);
    }
    let my_team = (state.team[tank_id] & 1) as usize;
    let mx = state.x_mm[tank_id];
    let my = state.y_mm[tank_id];
    let mut best = [(u8::MAX, i64::MAX, usize::MAX); MAX_ALLY_SLOTS];
    let mut count = 0usize;

    for i in 0..state.active_tanks {
        if i == tank_id || (state.team[i] & 1) as usize != my_team {
            continue;
        }
        let rank = if state.alive[i] && !state.disabled[i] {
            0u8
        } else if state.alive[i] {
            1u8
        } else {
            2u8
        };
        let dist = distance_mm(mx, my, state.x_mm[i], state.y_mm[i]);
        let key = (rank, dist, i);

        let mut idx = if count < MAX_ALLY_SLOTS {
            let pos = count;
            best[pos] = key;
            count += 1;
            pos
        } else if key < best[MAX_ALLY_SLOTS - 1] {
            best[MAX_ALLY_SLOTS - 1] = key;
            MAX_ALLY_SLOTS - 1
        } else {
            continue;
        };
        while idx > 0 && best[idx] < best[idx - 1] {
            best.swap(idx, idx - 1);
            idx -= 1;
        }
    }

    for k in 0..count {
        ids[k] = best[k].2;
    }
    (ids, count)
}

/// Zero-GC deterministic Top-K known enemy selector (up to `MAX_ENEMY_SLOTS`).
/// Filter: `enemy_known[my_team][i]`.
/// Priority: `(alive_ok && visible) < (alive_ok && !visible) < elim_known`,
/// tie-broken by ascending `distance_mm` to `enemy_last_x/y_mm`, then ascending `tank_id`.
pub fn select_top_k_enemies(
    state: &WorldState,
    tank_id: usize,
) -> ([usize; MAX_ENEMY_SLOTS], usize) {
    let mut ids = [0usize; MAX_ENEMY_SLOTS];
    if tank_id >= state.active_tanks {
        return (ids, 0);
    }
    let my_team = (state.team[tank_id] & 1) as usize;
    let mx = state.x_mm[tank_id];
    let my = state.y_mm[tank_id];
    let mut best = [(u8::MAX, i64::MAX, usize::MAX); MAX_ENEMY_SLOTS];
    let mut count = 0usize;

    for i in 0..state.active_tanks {
        if (state.team[i] & 1) as usize == my_team || !state.enemy_known[my_team][i] {
            continue;
        }
        let alive_ok = state.enemy_last_alive[my_team][i] && !state.enemy_last_disabled[my_team][i];
        let visible = state.enemy_visible[my_team][i];
        let rank = if alive_ok && visible {
            0u8
        } else if alive_ok {
            1u8
        } else {
            2u8
        };
        let dist = distance_mm(
            mx,
            my,
            state.enemy_last_x_mm[my_team][i],
            state.enemy_last_y_mm[my_team][i],
        );
        let key = (rank, dist, i);

        let mut idx = if count < MAX_ENEMY_SLOTS {
            let pos = count;
            best[pos] = key;
            count += 1;
            pos
        } else if key < best[MAX_ENEMY_SLOTS - 1] {
            best[MAX_ENEMY_SLOTS - 1] = key;
            MAX_ENEMY_SLOTS - 1
        } else {
            continue;
        };
        while idx > 0 && best[idx] < best[idx - 1] {
            best.swap(idx, idx - 1);
            idx -= 1;
        }
    }

    for k in 0..count {
        ids[k] = best[k].2;
    }
    (ids, count)
}

/// Populates `out` in-place with zero heap allocations and strict fog-of-war isolation.
pub fn build_observation(
    state: &WorldState,
    map: &MapGrid,
    tank_id: usize,
    phase_id: f32,
    ff_weight: f32,
    out: &mut TankObservation,
) {
    out.self_vec.fill(0.0);
    out.terrain_probes.fill(0.0);
    out.ally_mask.fill(0);
    out.enemy_mask.fill(0);
    for slot in &mut out.ally_tokens {
        slot.fill(0.0);
    }
    for slot in &mut out.enemy_tokens {
        slot.fill(0.0);
    }
    out.global_vec.fill(0.0);

    if tank_id >= state.active_tanks {
        return;
    }

    let my_team = (state.team[tank_id] & 1) as usize;
    let rot180 = my_team == 1;
    let spec = spec_for(state.class[tank_id]);
    let mx = state.x_mm[tank_id];
    let my = state.y_mm[tank_id];
    let hull = state.hull_brads[tank_id];
    let turret = state.turret_brads[tank_id];
    let h_cos = lut_cos_q15(hull) as f32 / 32_768.0;
    let h_sin = lut_sin_q15(hull) as f32 / 32_768.0;
    let t_rel = angle_diff_brads(turret, hull) as f32 / 32_768.0;
    let t_cos = lut_cos_q15(turret) as f32 / 32_768.0;
    let t_sin = lut_sin_q15(turret) as f32 / 32_768.0;

    let map_w_f = map.width_mm.max(1) as f32;
    let map_h_f = map.height_mm.max(1) as f32;

    // Obs v1.3 Team-1 rot180 canonicalization (Team 0 and Team 1 see identical geometry)
    let (obs_x, obs_y, obs_h_cos, obs_h_sin, obs_t_cos, obs_t_sin) = if rot180 {
        (
            (map.width_mm - mx) as f32 / map_w_f,
            (map.height_mm - my) as f32 / map_h_f,
            -h_cos,
            -h_sin,
            -t_cos,
            -t_sin,
        )
    } else {
        (
            mx as f32 / map_w_f,
            my as f32 / map_h_f,
            h_cos,
            h_sin,
            t_cos,
            t_sin,
        )
    };

    // Self vector (24 floats, Obs v1.3)
    out.self_vec[0] = obs_x;
    out.self_vec[1] = obs_y;
    out.self_vec[2] = obs_h_cos;
    out.self_vec[3] = obs_h_sin;
    out.self_vec[4] = obs_t_cos;
    out.self_vec[5] = obs_t_sin;
    out.self_vec[6] = t_rel;
    out.self_vec[7] = state.speed_mm_s[tank_id] as f32 / spec.max_speed_mm_s.max(1) as f32;
    out.self_vec[8] = state.hp[tank_id] as f32 / (spec.crew_max as i32).max(1) as f32;
    out.self_vec[9] = state.ammo[tank_id] as f32 / spec.ammo_max.max(1) as f32;
    out.self_vec[10] = state.reload_ticks[tank_id] as f32 / spec.reload_ticks.max(1) as f32;
    out.self_vec[11] = if state.alive[tank_id] { 1.0 } else { 0.0 };
    out.self_vec[12] = if state.disabled[tank_id] { 1.0 } else { 0.0 };
    out.self_vec[13] = if state.track_disabled(tank_id) {
        1.0
    } else {
        0.0
    };
    out.self_vec[14] = if state.gun_disabled(tank_id) {
        1.0
    } else {
        0.0
    };
    out.self_vec[15] = (state.idle_ticks[tank_id] as f32 / 1_350.0).min(1.0);
    out.self_vec[16] = (state.stuck_ticks[tank_id] as f32 / 45.0).min(1.0);
    out.self_vec[17] = if state.fired_this_tick[tank_id] {
        1.0
    } else {
        0.0
    };
    out.self_vec[18] = if state.last_fired_tick[tank_id] == 0 {
        1.0
    } else {
        let ticks_since_shot = state.tick.saturating_sub(state.last_fired_tick[tank_id]);
        (ticks_since_shot as f32 / 300.0).min(1.0)
    };
    let cls_idx = state.class[tank_id] as usize;
    if cls_idx < 4 {
        out.self_vec[19 + cls_idx] = 1.0;
    }
    // Canonical team bit is 0.0 after rot180 normalization (no team-id leak)
    out.self_vec[23] = 0.0;

    // Obs v1.3 Continuous Terrain Probes (16 floats: 8 egocentric dirs x [clear_dist_0_100m, near_wall_0_25m])
    const MAX_PROBE_MM: i64 = 100_000;
    const PROBE_STEP_MM: i64 = 5_000;
    const NEAR_WALL_MM: i64 = 25_000;
    let max_gx = (map.grid_w - 1) as i32;
    let max_gy = (map.grid_h - 1) as i32;
    for dir in 0..8usize {
        let ang = hull.wrapping_add((dir as u16) * 8_192);
        let c = lut_cos_q15(ang) as i64;
        let s = lut_sin_q15(ang) as i64;
        let mut clear_mm: i64 = MAX_PROBE_MM;
        let mut dist: i64 = PROBE_STEP_MM;
        while dist <= MAX_PROBE_MM {
            let px = mx as i64 + (dist * c) / 32_768;
            let py = my as i64 + (dist * s) / 32_768;
            let hit = if !(0..map.width_mm as i64).contains(&px)
                || !(0..map.height_mm as i64).contains(&py)
            {
                true
            } else {
                let gx = ((px as i32) / CELL_SIZE_MM).clamp(0, max_gx) as usize;
                let gy = ((py as i32) / CELL_SIZE_MM).clamp(0, max_gy) as usize;
                map.is_blocked_cell(gx, gy)
            };
            if hit {
                clear_mm = dist - PROBE_STEP_MM;
                break;
            }
            dist += PROBE_STEP_MM;
        }
        out.terrain_probes[dir * 2] = clear_mm as f32 / MAX_PROBE_MM as f32;
        out.terrain_probes[dir * 2 + 1] =
            1.0 - (clear_mm.min(NEAR_WALL_MM) as f32 / NEAR_WALL_MM as f32);
    }

    // Aggregate global stats across ALL active_tanks (supports 10v10 and 20v20)
    let mut allies_total = 0u32;
    let mut allies_alive = 0u32;
    let mut enemies_total = 0u32;
    let mut known_elim_enemies = 0u32;
    let mut team_hp_cur = 0i64;
    let mut team_hp_max = 0i64;
    for i in 0..state.active_tanks {
        let ispec = spec_for(state.class[i]);
        if (state.team[i] & 1) as usize == my_team {
            allies_total += 1;
            team_hp_max += ispec.crew_max as i64;
            if state.alive[i] && !state.disabled[i] {
                allies_alive += 1;
                team_hp_cur += state.hp[i] as i64;
            }
        } else {
            enemies_total += 1;
            if state.enemy_known[my_team][i]
                && (!state.enemy_last_alive[my_team][i] || state.enemy_last_disabled[my_team][i])
            {
                known_elim_enemies += 1;
            }
        }
    }

    let rot_sign = if rot180 { -1.0f32 } else { 1.0f32 };

    // Top-K ally slots (0..9) — relative dx/dy/dist keep fixed 1_000_000.0 (1000m) physical scale
    let (ally_ids, ally_count) = select_top_k_allies(state, tank_id);
    for (ally_slot, &i) in ally_ids.iter().enumerate().take(ally_count) {
        let ispec = spec_for(state.class[i]);
        out.ally_mask[ally_slot] = if state.alive[i] { 1 } else { 0 };
        let dx = (state.x_mm[i] - mx) as f32 / 1_000_000.0;
        let dy = (state.y_mm[i] - my) as f32 / 1_000_000.0;
        let rel_x = dx * h_cos + dy * h_sin;
        let rel_y = -dx * h_sin + dy * h_cos;
        let dist = distance_mm(mx, my, state.x_mm[i], state.y_mm[i]) as f32 / 1_000_000.0;
        let tok = &mut out.ally_tokens[ally_slot];
        tok[0] = rel_x;
        tok[1] = rel_y;
        tok[2] = dist;
        tok[3] = rot_sign * (lut_cos_q15(state.hull_brads[i]) as f32 / 32_768.0);
        tok[4] = rot_sign * (lut_sin_q15(state.hull_brads[i]) as f32 / 32_768.0);
        tok[5] = state.hp[i] as f32 / (ispec.crew_max as i32).max(1) as f32;
        tok[6] = state.ammo[i] as f32 / ispec.ammo_max.max(1) as f32;
        tok[7] = state.reload_ticks[i] as f32 / ispec.reload_ticks.max(1) as f32;
        tok[8] = if state.alive[i] { 1.0 } else { 0.0 };
        tok[9] = if state.disabled[i] { 1.0 } else { 0.0 };
        tok[10] = if state.track_disabled(i) { 1.0 } else { 0.0 };
        let ci = state.class[i] as usize;
        if ci < 4 {
            tok[11 + ci] = 1.0;
        }
    }

    // Top-K enemy slots (0..10) — 1:1 with physics::find_enemy_by_slot
    let (enemy_ids, enemy_count) = select_top_k_enemies(state, tank_id);
    for (enemy_slot, &i) in enemy_ids.iter().enumerate().take(enemy_count) {
        let ispec = spec_for(state.class[i]);
        let visible = state.enemy_visible[my_team][i];
        out.enemy_mask[enemy_slot] = 1;
        let ex = state.enemy_last_x_mm[my_team][i];
        let ey = state.enemy_last_y_mm[my_team][i];
        let dx = (ex - mx) as f32 / 1_000_000.0;
        let dy = (ey - my) as f32 / 1_000_000.0;
        let rel_x = dx * h_cos + dy * h_sin;
        let rel_y = -dx * h_sin + dy * h_cos;
        let dist = distance_mm(mx, my, ex, ey) as f32 / 1_000_000.0;
        let tok = &mut out.enemy_tokens[enemy_slot];
        tok[0] = rel_x;
        tok[1] = rel_y;
        tok[2] = dist;
        tok[3] = if visible { 1.0 } else { 0.0 };
        tok[4] = (state.enemy_memory_age[my_team][i] as f32 / 300.0).min(1.0);
        // Strictly avoid omniscient HP/heading leak when stale (visible == false)
        tok[5] = if visible {
            state.hp[i] as f32 / (ispec.crew_max as i32).max(1) as f32
        } else {
            0.0
        };
        tok[6] = if visible {
            rot_sign * (lut_cos_q15(state.hull_brads[i]) as f32 / 32_768.0)
        } else {
            0.0
        };
        tok[7] = if visible {
            rot_sign * (lut_sin_q15(state.hull_brads[i]) as f32 / 32_768.0)
        } else {
            0.0
        };
        tok[8] = if visible && state.track_disabled(i) {
            1.0
        } else {
            0.0
        };
        tok[9] = if visible && state.gun_disabled(i) {
            1.0
        } else {
            0.0
        };
        tok[10] = if state.enemy_last_alive[my_team][i] {
            1.0
        } else {
            0.0
        };
        tok[11] = if state.enemy_last_disabled[my_team][i] {
            1.0
        } else {
            0.0
        };
        // Threat heuristic feature (inside token)
        tok[12] = (1.0 - dist).clamp(0.0, 1.0);
        let ci = state.class[i] as usize;
        if ci < 4 {
            tok[13 + ci] = 1.0;
        }
    }

    // Global vector (7 floats, zero omniscient enemy count leak)
    out.global_vec[0] = (state.tick as f32 / 14_400.0).min(1.0);
    out.global_vec[1] = allies_alive as f32 / allies_total.max(1) as f32;
    out.global_vec[2] = known_elim_enemies as f32 / enemies_total.max(1) as f32;
    out.global_vec[3] = team_hp_cur as f32 / team_hp_max.max(1) as f32;
    out.global_vec[4] = phase_id;
    out.global_vec[5] = ff_weight;
    out.global_vec[6] = 0.0;
}
