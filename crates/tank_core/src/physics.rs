//! Deterministic 30 Hz movement integration, fog-of-war detection, swept projectile resolution, and step.

use crate::action::TankAction;
use crate::armor::{resolve_hit, ShellOutcome};
use crate::class_table::spec_for;
use crate::event::{EventKind, SimEvent};
use crate::execution::{check_fire_legality, slew_toward};
use crate::fixed::{angle_diff_brads, atan2_brads, lut_cos_q15, lut_sin_q15, TICK_RATE_HZ};
use crate::los::{distance_mm, FIRING_REVEAL_RANGE_MM};
use crate::map::{MapGrid, CELL_SIZE_MM, GRID_H, GRID_W, MAP_HEIGHT_MM, MAP_WIDTH_MM};
use crate::projectile::{swept_segment_vs_obb, Projectile};
use crate::state::{WorldState, MAX_PROJECTILES};

pub const IDLE_EXPOSURE_TICKS: u16 = 1_350;
pub const IDLE_RESET_RADIUS_MM: i64 = 25_000;

pub fn step_world(state: &mut WorldState, map: &MapGrid, actions: &[TankAction]) {
    state.tick += 1;
    state.events.clear();
    let prev_hp = state.hp;
    if state.tick == 1 {
        update_detection(state, map);
    }

    // 1. Update tanks (movement + wall-sliding + separation + fog-safe turret slew + firing)
    for i in 0..state.active_tanks {
        state.fired_this_tick[i] = false;
        if !state.alive[i] || state.disabled[i] {
            state.speed_mm_s[i] = 0;
            state.rem_x[i] = 0;
            state.rem_y[i] = 0;
            continue;
        }
        if state.reload_ticks[i] > 0 {
            state.reload_ticks[i] -= 1;
        }
        let act = actions.get(i).copied().unwrap_or_default();
        let spec = spec_for(state.class[i]);

        // Movement (physical execution of desired direction & speed magnitude with footprint + axis wall-sliding)
        if !state.track_disabled(i) && act.move_dir < 8 {
            let desired_world_dir = state.hull_brads[i].wrapping_add((act.move_dir as u16) * 8192);
            let rel = angle_diff_brads(desired_world_dir, state.hull_brads[i]).abs();
            let tactical_reverse = act.speed_level == 0 && rel >= 24_576; // 135..225 deg

            let speed_pct = match act.speed_level {
                0 => 35,
                1 => 65,
                _ => 100,
            };
            let target_speed = (spec.max_speed_mm_s * speed_pct) / 100;

            if !tactical_reverse {
                let h_num = spec.hull_turn_brads_s + state.hull_turn_rem[i] as i32;
                let step_turn = h_num / TICK_RATE_HZ;
                state.hull_turn_rem[i] = (h_num % TICK_RATE_HZ) as i16;
                state.hull_brads[i] =
                    slew_toward(state.hull_brads[i], desired_world_dir, step_turn);
            }
            let desired_signed = if tactical_reverse {
                -target_speed
            } else {
                target_speed
            };
            let accel_step = 400; // 12 m/s^2 deterministic integer acceleration at 30 Hz
            let cur_spd = state.speed_mm_s[i];
            let signed_speed = if desired_signed > cur_spd {
                (cur_spd + accel_step).min(desired_signed)
            } else {
                (cur_spd - accel_step).max(desired_signed)
            };
            state.speed_mm_s[i] = signed_speed;

            let cos_q15 = lut_cos_q15(state.hull_brads[i]) as i64;
            let sin_q15 = lut_sin_q15(state.hull_brads[i]) as i64;
            let vx = (signed_speed as i64 * cos_q15) / 32_768;
            let vy = (signed_speed as i64 * sin_q15) / 32_768;

            let nx_num = vx + (state.rem_x[i] as i64);
            let dx = (nx_num / TICK_RATE_HZ as i64) as i32;
            state.rem_x[i] = (nx_num % TICK_RATE_HZ as i64) as i16;

            let ny_num = vy + (state.rem_y[i] as i64);
            let dy = (ny_num / TICK_RATE_HZ as i64) as i32;
            state.rem_y[i] = (ny_num % TICK_RATE_HZ as i64) as i16;

            let r_fp = spec.separation_radius_mm;
            let cur_x = state.x_mm[i];
            let cur_y = state.y_mm[i];
            let cand_x = (cur_x + dx).clamp(5_000, MAP_WIDTH_MM - 5_000);
            let cand_y = (cur_y + dy).clamp(5_000, MAP_HEIGHT_MM - 5_000);

            let can_full = !footprint_blocked(map, cand_x, cand_y, r_fp)
                && !overlaps_other_tank(state, i, cand_x, cand_y);
            if can_full {
                state.x_mm[i] = cand_x;
                state.y_mm[i] = cand_y;
                state.stuck_ticks[i] = 0;
            } else {
                // Axis-separated wall sliding
                let can_x = cand_x != cur_x
                    && !footprint_blocked(map, cand_x, cur_y, r_fp)
                    && !overlaps_other_tank(state, i, cand_x, cur_y);
                let can_y = cand_y != cur_y
                    && !footprint_blocked(map, cur_x, cand_y, r_fp)
                    && !overlaps_other_tank(state, i, cur_x, cand_y);
                if can_x {
                    state.x_mm[i] = cand_x;
                    state.rem_y[i] = 0;
                    state.stuck_ticks[i] = 0;
                } else if can_y {
                    state.y_mm[i] = cand_y;
                    state.rem_x[i] = 0;
                    state.stuck_ticks[i] = 0;
                } else {
                    state.speed_mm_s[i] = 0;
                    state.rem_x[i] = 0;
                    state.rem_y[i] = 0;
                    state.stuck_ticks[i] = state.stuck_ticks[i].saturating_add(1);
                }
            }
        } else {
            state.speed_mm_s[i] = 0;
            state.rem_x[i] = 0;
            state.rem_y[i] = 0;
            state.stuck_ticks[i] = 0;
        }

        // Turret slew toward target_slot using ONLY team fog-of-war / last-known memory (no omniscient leak)
        let my_team = (state.team[i] & 1) as usize;
        let mut desired_aim = state.turret_brads[i];
        let mut has_valid_target = false;
        if act.target_slot < 10 {
            let tid_opt = find_enemy_by_slot(state, state.team[i], act.target_slot);
            if let Some(tid) = tid_opt.filter(|&t| {
                state.enemy_known[my_team][t]
                    && state.enemy_last_alive[my_team][t]
                    && !state.enemy_last_disabled[my_team][t]
            }) {
                let tx = state.enemy_last_x_mm[my_team][tid];
                let ty = state.enemy_last_y_mm[my_team][tid];
                desired_aim = atan2_brads((ty - state.y_mm[i]) as i64, (tx - state.x_mm[i]) as i64);
                has_valid_target = true;
            }
        } else if act.target_slot == 10 {
            desired_aim = state.hull_brads[i];
        }
        let t_num = spec.turret_turn_brads_s + state.turret_turn_rem[i] as i32;
        let turret_step = t_num / TICK_RATE_HZ;
        state.turret_turn_rem[i] = (t_num % TICK_RATE_HZ) as i16;
        state.turret_brads[i] = slew_toward(state.turret_brads[i], desired_aim, turret_step);

        // Fire command gated strictly by physical legality + valid target
        if act.fire_cmd == 1 && has_valid_target {
            let aim_err = angle_diff_brads(desired_aim, state.turret_brads[i]).abs();
            if check_fire_legality(state, i, aim_err) == crate::action::FireMaskReason::Legal {
                if let Some(slot) = state.projectiles.iter().position(|p| !p.active) {
                    state.projectiles[slot] = Projectile::spawn(
                        i as u8,
                        state.team[i],
                        state.class[i],
                        state.x_mm[i],
                        state.y_mm[i],
                        state.turret_brads[i],
                    );
                    state.reload_ticks[i] = spec.reload_ticks;
                    state.ammo[i] = state.ammo[i].saturating_sub(1);
                    state.fired_this_tick[i] = true;
                    state.last_fired_tick[i] = state.tick;
                    apply_firing_reveal(state, map, i);
                }
            }
        }
    }

    // 2. Advance projectiles & resolve earliest swept collision (terrain vs OBB, 30 Hz tick-accurate)
    for pi in 0..MAX_PROJECTILES {
        if !state.projectiles[pi].active {
            continue;
        }
        let (x0, y0, x1, y1) = state.projectiles[pi].advance_tick();
        if state.projectiles[pi].ticks_alive > 60
            || x1 < 0
            || x1 > MAP_WIDTH_MM as i64
            || y1 < 0
            || y1 > MAP_HEIGHT_MM as i64
        {
            state.projectiles[pi].active = false;
            continue;
        }
        let terrain_t = map.swept_segment_first_blocker_t_q15(x0, y0, x1, y1);

        let owner = state.projectiles[pi].owner_id as usize;
        let mut best: Option<(usize, crate::projectile::SweptHit)> = None;
        for ti in 0..state.active_tanks {
            if ti == owner || !state.alive[ti] || state.disabled[ti] {
                continue;
            }
            let dspec = spec_for(state.class[ti]);
            if let Some(hit) = swept_segment_vs_obb(
                x0,
                y0,
                x1,
                y1,
                state.x_mm[ti] as i64,
                state.y_mm[ti] as i64,
                state.hull_brads[ti],
                dspec.half_length_mm as i64,
                dspec.half_width_mm as i64,
            ) {
                if best.is_none_or(|(_, b)| hit.t_q15 < b.t_q15) {
                    best = Some((ti, hit));
                }
            }
        }

        // If terrain blocker is hit before (or at the same t as) any tank OBB, shell stops at terrain.
        if let Some(tt) = terrain_t {
            if best.is_none_or(|(_, b)| tt <= b.t_q15) {
                state.projectiles[pi].active = false;
                continue;
            }
        }

        if let Some((ti, hit)) = best {
            let p = state.projectiles[pi];
            state.projectiles[pi].active = false;
            let aspec = spec_for(p.class);
            let dspec = spec_for(state.class[ti]);
            let dist_m =
                distance_mm(p.origin_x_mm, p.origin_y_mm, state.x_mm[ti], state.y_mm[ti]) / 1_000;
            // Compute 2D horizontal impact angle relative to exact struck plate outward normal
            let plate_normal = state.hull_brads[ti].wrapping_add(hit.plate_normal_offset_brads);
            let incoming_rev = p.heading_brads.wrapping_add(32_768);
            let mut impact_ang = angle_diff_brads(incoming_rev, plate_normal).unsigned_abs() as u16;
            if impact_ang > 16_384 {
                impact_ang = 32_768u16.saturating_sub(impact_ang).min(16_384);
            }

            let res = resolve_hit(aspec, dspec, hit.sector, impact_ang, dist_m);
            state.hp[ti] = (state.hp[ti] - res.hp_damage).max(0);
            state.track_hp[ti] = (state.track_hp[ti] - res.track_damage).max(0);
            state.gun_hp[ti] = (state.gun_hp[ti] - res.gun_damage).max(0);

            let ev_kind = match res.outcome {
                ShellOutcome::Ricochet => EventKind::Ricochet,
                ShellOutcome::NonPenetration => EventKind::NonPenetration,
                ShellOutcome::Penetration => {
                    if hit.sector != crate::armor::HitSector::Front {
                        EventKind::FlankHit
                    } else {
                        EventKind::Penetration
                    }
                }
            };
            state.events.push(SimEvent {
                kind: ev_kind,
                tick: state.tick,
                actor_id: p.owner_id,
                target_id: ti as u8,
                value: res.hp_damage,
            });
            let shooter_team = (p.team & 1) as usize;
            let victim_team = (state.team[ti] & 1) as usize;
            if shooter_team == victim_team {
                state.events.push(SimEvent {
                    kind: EventKind::FriendlyFire,
                    tick: state.tick,
                    actor_id: p.owner_id,
                    target_id: ti as u8,
                    value: res.hp_damage,
                });
            }
            let other_team = 1 - victim_team;
            if state.hp[ti] <= 0 {
                state.alive[ti] = false;
                if state.enemy_visible[other_team][ti]
                    || (other_team == shooter_team && state.enemy_known[other_team][ti])
                {
                    state.enemy_known[other_team][ti] = true;
                    state.enemy_last_x_mm[other_team][ti] = state.x_mm[ti];
                    state.enemy_last_y_mm[other_team][ti] = state.y_mm[ti];
                    state.enemy_memory_age[other_team][ti] = 0;
                    state.enemy_last_alive[other_team][ti] = false;
                }
                state.events.push(SimEvent {
                    kind: EventKind::TankDestroyed,
                    tick: state.tick,
                    actor_id: p.owner_id,
                    target_id: ti as u8,
                    value: 0,
                });
            } else if state.track_disabled(ti) && state.gun_disabled(ti) {
                state.disabled[ti] = true;
                state.hp[ti] = 0;
                if state.enemy_visible[other_team][ti]
                    || (other_team == shooter_team && state.enemy_known[other_team][ti])
                {
                    state.enemy_known[other_team][ti] = true;
                    state.enemy_last_x_mm[other_team][ti] = state.x_mm[ti];
                    state.enemy_last_y_mm[other_team][ti] = state.y_mm[ti];
                    state.enemy_memory_age[other_team][ti] = 0;
                    state.enemy_last_disabled[other_team][ti] = true;
                }
                state.events.push(SimEvent {
                    kind: EventKind::ModuleDisabled,
                    tick: state.tick,
                    actor_id: p.owner_id,
                    target_id: ti as u8,
                    value: 0,
                });
            }
        }
    }

    // 3. Deferred ammo==0 disable: only after all in-flight projectiles from that tank resolve
    for i in 0..state.active_tanks {
        if state.alive[i] && !state.disabled[i] && state.ammo[i] == 0 {
            let has_in_flight = state
                .projectiles
                .iter()
                .any(|p| p.active && p.owner_id == i as u8);
            if !has_in_flight {
                state.disabled[i] = true;
                state.hp[i] = 0;
                let other_team = 1 - ((state.team[i] & 1) as usize);
                if state.enemy_visible[other_team][i] {
                    state.enemy_last_disabled[other_team][i] = true;
                }
                state.events.push(SimEvent {
                    kind: EventKind::ModuleDisabled,
                    tick: state.tick,
                    actor_id: i as u8,
                    target_id: i as u8,
                    value: 0,
                });
            }
        }
    }

    // 3.5. Anti-stalemate 45s idle-exposure counter (integer mm anti-dithering anchor >= 25m or combat reset)
    for i in 0..state.active_tanks {
        if !state.alive[i] || state.disabled[i] {
            state.idle_ticks[i] = 0;
            continue;
        }
        let dist_anchor = distance_mm(
            state.x_mm[i],
            state.y_mm[i],
            state.idle_anchor_x_mm[i],
            state.idle_anchor_y_mm[i],
        );
        if dist_anchor >= IDLE_RESET_RADIUS_MM
            || state.fired_this_tick[i]
            || state.hp[i] < prev_hp[i]
        {
            state.idle_ticks[i] = 0;
            state.idle_anchor_x_mm[i] = state.x_mm[i];
            state.idle_anchor_y_mm[i] = state.y_mm[i];
        } else {
            state.idle_ticks[i] = state.idle_ticks[i].saturating_add(1);
        }
    }

    // 4. End-of-tick LOS cell invalidation & asymmetric fog-of-war detection (zero 1-tick stale obs at 5 Hz)
    update_detection(state, map);
}

fn footprint_blocked(map: &MapGrid, cx: i32, cy: i32, radius_mm: i32) -> bool {
    let r = radius_mm.max(0);
    let pts = [
        (cx, cy),
        (cx - r, cy - r),
        (cx + r, cy - r),
        (cx - r, cy + r),
        (cx + r, cy + r),
    ];
    for (px, py) in pts {
        let gx = (px / CELL_SIZE_MM).clamp(0, (GRID_W - 1) as i32) as usize;
        let gy = (py / CELL_SIZE_MM).clamp(0, (GRID_H - 1) as i32) as usize;
        if map.is_blocked_cell(gx, gy) {
            return true;
        }
    }
    false
}

fn update_detection(state: &mut WorldState, map: &MapGrid) {
    let n = state.active_tanks;
    state.los.sync_tank_cells(n, &state.x_mm, &state.y_mm);
    let force_geom = state.tick.is_multiple_of(6);

    for team in 0..2usize {
        for e in 0..n {
            if state.team[e] as usize == team {
                continue;
            }
            if !state.alive[e] {
                state.enemy_visible[team][e] = false;
                continue;
            }
            let mut spotted = state.idle_ticks[e] >= IDLE_EXPOSURE_TICKS;
            if !spotted {
                for o in 0..n {
                    if state.team[o] as usize != team || !state.alive[o] || state.disabled[o] {
                        continue;
                    }
                    let dist =
                        distance_mm(state.x_mm[o], state.y_mm[o], state.x_mm[e], state.y_mm[e]);
                    let ospec = spec_for(state.class[o]);
                    let view_mm = ospec.view_range_mm as i64;
                    let recently_fired_reveal = state.fired_this_tick[e]
                        || (state.last_fired_tick[e] > 0
                            && state.tick.saturating_sub(state.last_fired_tick[e]) < 6);
                    if recently_fired_reveal
                        && dist <= FIRING_REVEAL_RANGE_MM
                        && state.los.query_or_update(
                            map,
                            o,
                            state.x_mm[o],
                            state.y_mm[o],
                            e,
                            state.x_mm[e],
                            state.y_mm[e],
                            true,
                        )
                    {
                        spotted = true;
                        break;
                    }
                    if dist <= view_mm
                        && state.los.query_or_update(
                            map,
                            o,
                            state.x_mm[o],
                            state.y_mm[o],
                            e,
                            state.x_mm[e],
                            state.y_mm[e],
                            force_geom,
                        )
                    {
                        spotted = true;
                        break;
                    }
                }
            }
            if spotted {
                state.enemy_visible[team][e] = true;
                state.enemy_known[team][e] = true;
                state.enemy_last_x_mm[team][e] = state.x_mm[e];
                state.enemy_last_y_mm[team][e] = state.y_mm[e];
                state.enemy_memory_age[team][e] = 0;
                state.enemy_last_alive[team][e] = state.alive[e];
                state.enemy_last_disabled[team][e] = state.disabled[e];
            } else {
                state.enemy_visible[team][e] = false;
                if state.enemy_known[team][e] {
                    state.enemy_memory_age[team][e] =
                        state.enemy_memory_age[team][e].saturating_add(1);
                }
            }
        }
    }
}

fn overlaps_other_tank(state: &WorldState, idx: usize, cand_x: i32, cand_y: i32) -> bool {
    let r_self = spec_for(state.class[idx]).separation_radius_mm as i64;
    for j in 0..state.active_tanks {
        if j == idx || !state.alive[j] {
            continue;
        }
        let min_dist = r_self + spec_for(state.class[j]).separation_radius_mm as i64;
        let dx = (cand_x as i64) - (state.x_mm[j] as i64);
        let dy = (cand_y as i64) - (state.y_mm[j] as i64);
        if dx * dx + dy * dy < min_dist * min_dist {
            return true;
        }
    }
    false
}

fn find_enemy_by_slot(state: &WorldState, my_team: u8, slot: u8) -> Option<usize> {
    let mut seen = 0u8;
    for (i, &team) in state.team.iter().enumerate().take(state.active_tanks) {
        if team != my_team {
            if seen == slot {
                return Some(i);
            }
            seen += 1;
        }
    }
    None
}

fn apply_firing_reveal(state: &mut WorldState, map: &MapGrid, shooter: usize) {
    let shooter_team = (state.team[shooter] & 1) as usize;
    let enemy_team = 1 - shooter_team;
    for o in 0..state.active_tanks {
        if (state.team[o] & 1) as usize != enemy_team || !state.alive[o] || state.disabled[o] {
            continue;
        }
        let dist = distance_mm(
            state.x_mm[o],
            state.y_mm[o],
            state.x_mm[shooter],
            state.y_mm[shooter],
        );
        if dist <= FIRING_REVEAL_RANGE_MM
            && state.los.query_or_update(
                map,
                o,
                state.x_mm[o],
                state.y_mm[o],
                shooter,
                state.x_mm[shooter],
                state.y_mm[shooter],
                true,
            )
        {
            state.enemy_visible[enemy_team][shooter] = true;
            state.enemy_known[enemy_team][shooter] = true;
            state.enemy_last_x_mm[enemy_team][shooter] = state.x_mm[shooter];
            state.enemy_last_y_mm[enemy_team][shooter] = state.y_mm[shooter];
            state.enemy_memory_age[enemy_team][shooter] = 0;
            state.enemy_last_alive[enemy_team][shooter] = state.alive[shooter];
            state.enemy_last_disabled[enemy_team][shooter] = state.disabled[shooter];
            break;
        }
    }
}
