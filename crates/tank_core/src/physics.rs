//! Deterministic 30 Hz movement integration, fog-of-war detection, swept projectile resolution, and step.

use crate::action::TankAction;
use crate::armor::{base_armor_for_sector, resolve_hit, HitSector, ShellOutcome};
use crate::class_table::spec_for;
use crate::event::{EventKind, SimEvent};
use crate::execution::{check_fire_legality, slew_toward};
use crate::fixed::{angle_diff_brads, atan2_brads, lut_cos_q15, lut_sin_q15, TICK_RATE_HZ};
use crate::los::{distance_mm, FIRING_REVEAL_RANGE_MM};
use crate::map::{MapGrid, CELL_SIZE_MM};
use crate::observation::select_top_k_enemies;
use crate::projectile::{swept_segment_vs_obb, Projectile};
use crate::state::{
    WorldState, BIT_BOW, BIT_CMDR, BIT_DRIVER, BIT_GUNNER, BIT_LOADER, MAX_PROJECTILES, MAX_TANKS,
};

pub const IDLE_EXPOSURE_TICKS: u16 = 1_350;
pub const RECON_NO_COMBAT_TICKS: u32 = 1_800; // 60s at 30 Hz anti-hide-and-seek radio ping
pub const IDLE_RESET_RADIUS_MM: i64 = 25_000;
pub const CREW_SWAP_LOCK_TICKS: u16 = 105; // 3.5s at 30 Hz
pub const FRONT_MODULE_LOCK_TICKS: u16 = 90; // 3.0s at 30 Hz
pub const REAR_ENGINE_LOCK_TICKS: u16 = 150; // 5.0s at 30 Hz
pub const FIRE_FPE_TICKS: u16 = 180; // 6.0s at 30 Hz
pub const FIRE_BURNOUT_TICKS: u16 = 150; // 5.0s at 30 Hz
pub const SIDE_AMMO_RACK_MAX_BPS: u64 = 3_500; // 35.0% max at full ammo, 0% when empty

/// GUARD_C: Kill up to `count` living crew members along `priority`, triggering 105t swap lock
/// ONLY on 1->0 transitions of DRIVER or GUNNER, and keeping `state.hp[ti] == crew_alive`.
fn apply_crew_losses(state: &mut WorldState, ti: usize, count: u8, priority: &[u8]) -> u8 {
    let mut killed = 0u8;
    for &bit in priority {
        if killed >= count {
            break;
        }
        if (state.crew_mask[ti] & bit) != 0 {
            state.crew_mask[ti] &= !bit;
            killed += 1;
            if bit == BIT_DRIVER {
                state.swap_move_lock_ticks[ti] =
                    state.swap_move_lock_ticks[ti].max(CREW_SWAP_LOCK_TICKS);
            } else if bit == BIT_GUNNER {
                state.swap_gun_lock_ticks[ti] =
                    state.swap_gun_lock_ticks[ti].max(CREW_SWAP_LOCK_TICKS);
            }
        }
    }
    state.hp[ti] = state.crew_alive(ti) as i32;
    killed
}

/// GUARD_B: Decrement `fpe_charges` IMMEDIATELY on 1st fire start; 2nd fire escalates to burnout;
/// hitting an already-burning-out tank is a no-op (never extends burnout timer).
fn trigger_fire(state: &mut WorldState, ti: usize, actor_id: u8) {
    if state.burnout_ticks[ti] > 0 {
        return;
    }
    if state.fpe_charges[ti] > 0 {
        state.fpe_charges[ti] -= 1;
        state.fire_ticks[ti] = FIRE_FPE_TICKS;
    } else {
        state.fire_ticks[ti] = 0;
        state.burnout_ticks[ti] = FIRE_BURNOUT_TICKS;
    }
    state.events.push(SimEvent {
        kind: EventKind::FireStart,
        tick: state.tick,
        actor_id,
        target_id: ti as u8,
        value: 0,
    });
}

fn destroy_tank(
    state: &mut WorldState,
    ti: usize,
    actor_id: u8,
    shooter_team: usize,
    cause_event: EventKind,
) {
    state.alive[ti] = false;
    state.hp[ti] = 0;
    state.fire_ticks[ti] = 0;
    state.burnout_ticks[ti] = 0;
    let victim_team = (state.team[ti] & 1) as usize;
    let other_team = 1 - victim_team;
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
        kind: cause_event,
        tick: state.tick,
        actor_id,
        target_id: ti as u8,
        value: 0,
    });
    state.events.push(SimEvent {
        kind: EventKind::TankDestroyed,
        tick: state.tick,
        actor_id,
        target_id: ti as u8,
        value: 0,
    });
}

pub fn step_world(state: &mut WorldState, map: &MapGrid, actions: &[TankAction]) {
    state.tick += 1;
    state.events.clear();
    let prev_hp = state.hp;
    let mut penetrated_this_tick = [false; MAX_TANKS];
    if state.tick == 1 {
        update_detection(state, map);
    }

    // 0. Tick-start module/swap lock & auto-FPE fire/burnout timers (30 Hz)
    for i in 0..state.active_tanks {
        if !state.alive[i] || state.disabled[i] {
            continue;
        }
        state.swap_move_lock_ticks[i] = state.swap_move_lock_ticks[i].saturating_sub(1);
        state.swap_gun_lock_ticks[i] = state.swap_gun_lock_ticks[i].saturating_sub(1);
        state.engine_lock_ticks[i] = state.engine_lock_ticks[i].saturating_sub(1);
        state.breech_lock_ticks[i] = state.breech_lock_ticks[i].saturating_sub(1);

        if state.fire_ticks[i] > 0 {
            state.fire_ticks[i] -= 1;
            if state.fire_ticks[i] == 0 {
                apply_crew_losses(
                    state,
                    i,
                    1,
                    &[BIT_BOW, BIT_LOADER, BIT_CMDR, BIT_GUNNER, BIT_DRIVER],
                );
                if state.crew_alive(i) < 2 {
                    let other_team = 1 - ((state.team[i] & 1) as usize);
                    destroy_tank(state, i, i as u8, other_team, EventKind::CrewKo);
                    continue;
                }
            }
        }
        if state.burnout_ticks[i] > 0 {
            state.burnout_ticks[i] -= 1;
            if state.burnout_ticks[i] == 0 {
                let other_team = 1 - ((state.team[i] & 1) as usize);
                destroy_tank(state, i, i as u8, other_team, EventKind::FireBurnout);
                continue;
            }
        }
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
            let near_edge = state.x_mm[i] < 30_000
                || state.x_mm[i] > map.width_mm - 30_000
                || state.y_mm[i] < 30_000
                || state.y_mm[i] > map.height_mm - 30_000;
            let target_speed = if near_edge {
                (spec.max_speed_mm_s * speed_pct * 55) / 10_000
            } else {
                (spec.max_speed_mm_s * speed_pct) / 100
            };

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
            let cand_x = (cur_x + dx).clamp(5_000, map.width_mm - 5_000);
            let cand_y = (cur_y + dy).clamp(5_000, map.height_mm - 5_000);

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
            let tid_opt = find_enemy_by_slot(state, i, act.target_slot);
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
                    state.reload_ticks[i] = if state.loader_ko(i) {
                        (spec.reload_ticks * 3) / 2
                    } else {
                        spec.reload_ticks
                    };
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
            || x1 > map.width_mm as i64
            || y1 < 0
            || y1 > map.height_mm as i64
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
            let ev_kind = match res.outcome {
                ShellOutcome::Ricochet => EventKind::Ricochet,
                ShellOutcome::NonPenetration => EventKind::NonPenetration,
                ShellOutcome::Penetration => {
                    if hit.sector != HitSector::Front {
                        EventKind::FlankHit
                    } else {
                        EventKind::Penetration
                    }
                }
            };
            let shooter_team = (p.team & 1) as usize;
            let victim_team = (state.team[ti] & 1) as usize;
            if shooter_team != victim_team {
                state.last_combat_tick = state.tick;
            }
            let mut crew_lost = 0u8;
            let mut ammo_detonated = false;

            if res.outcome == ShellOutcome::Penetration {
                penetrated_this_tick[ti] = true;
                let excess_pen_mm = (res.pen_x800 / 800) - res.effective_armor_mm;
                let base_armor = base_armor_for_sector(dspec, hit.sector);
                let overmatch = (aspec.caliber_mm as i64) >= base_armor * 3;

                match hit.sector {
                    HitSector::Front => {
                        let loss = if excess_pen_mm >= 60 || overmatch {
                            2
                        } else {
                            1
                        };
                        crew_lost = apply_crew_losses(
                            state,
                            ti,
                            loss,
                            &[BIT_DRIVER, BIT_BOW, BIT_GUNNER, BIT_LOADER, BIT_CMDR],
                        );
                        if excess_pen_mm >= 30 {
                            state.breech_lock_ticks[ti] =
                                state.breech_lock_ticks[ti].max(FRONT_MODULE_LOCK_TICKS);
                        }
                    }
                    HitSector::Side => {
                        let loss = if excess_pen_mm >= 60 { 3 } else { 2 };
                        crew_lost = apply_crew_losses(
                            state,
                            ti,
                            loss,
                            &[BIT_GUNNER, BIT_LOADER, BIT_CMDR, BIT_DRIVER, BIT_BOW],
                        );
                        let ammo_rack_bps = if state.ammo[ti] > 0 && dspec.ammo_max > 0 {
                            (SIDE_AMMO_RACK_MAX_BPS * (state.ammo[ti] as u64))
                                / (dspec.ammo_max as u64)
                        } else {
                            0
                        };
                        if ammo_rack_bps > 0
                            && (state.rng.combat.next_u64() % 10_000) < ammo_rack_bps
                        {
                            ammo_detonated = true;
                        }
                    }
                    HitSector::Rear => {
                        state.engine_lock_ticks[ti] =
                            state.engine_lock_ticks[ti].max(REAR_ENGINE_LOCK_TICKS);
                        trigger_fire(state, ti, p.owner_id);
                        if excess_pen_mm >= 50 {
                            crew_lost = apply_crew_losses(
                                state,
                                ti,
                                1,
                                &[BIT_LOADER, BIT_CMDR, BIT_BOW, BIT_GUNNER, BIT_DRIVER],
                            );
                        }
                    }
                }
            }

            state.events.push(SimEvent {
                kind: ev_kind,
                tick: state.tick,
                actor_id: p.owner_id,
                target_id: ti as u8,
                value: crew_lost as i32,
            });
            if shooter_team == victim_team && res.outcome == ShellOutcome::Penetration {
                state.events.push(SimEvent {
                    kind: EventKind::FriendlyFire,
                    tick: state.tick,
                    actor_id: p.owner_id,
                    target_id: ti as u8,
                    value: crew_lost as i32,
                });
            }

            if ammo_detonated {
                destroy_tank(
                    state,
                    ti,
                    p.owner_id,
                    shooter_team,
                    EventKind::AmmoRackDetonation,
                );
            } else if state.alive[ti] && state.crew_alive(ti) < 2 {
                destroy_tank(state, ti, p.owner_id, shooter_team, EventKind::CrewKo);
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
            || penetrated_this_tick[i]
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
    let max_gx = (map.grid_w - 1) as i32;
    let max_gy = (map.grid_h - 1) as i32;
    let pts = [
        (cx, cy),
        (cx - r, cy - r),
        (cx + r, cy - r),
        (cx - r, cy + r),
        (cx + r, cy + r),
    ];
    for (px, py) in pts {
        let gx = (px / CELL_SIZE_MM).clamp(0, max_gx) as usize;
        let gy = (py / CELL_SIZE_MM).clamp(0, max_gy) as usize;
        if map.is_blocked_cell(gx, gy) {
            return true;
        }
    }
    false
}

fn update_detection(state: &mut WorldState, map: &MapGrid) {
    let n = state.active_tanks;
    state
        .los
        .sync_tank_cells(n, map.grid_w, map.grid_h, &state.x_mm, &state.y_mm);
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
            let recon_ping =
                state.tick.saturating_sub(state.last_combat_tick) >= RECON_NO_COMBAT_TICKS;
            let mut spotted = recon_ping || state.idle_ticks[e] >= IDLE_EXPOSURE_TICKS;
            if !spotted {
                for o in 0..n {
                    if state.team[o] as usize != team || !state.alive[o] || state.disabled[o] {
                        continue;
                    }
                    let dist =
                        distance_mm(state.x_mm[o], state.y_mm[o], state.x_mm[e], state.y_mm[e]);
                    let ospec = spec_for(state.class[o]);
                    let mut view_mm = ospec.view_range_mm as i64;
                    if state.cmdr_ko(o) {
                        view_mm = (view_mm * 85) / 100;
                    }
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

pub fn find_enemy_by_slot(state: &WorldState, tank_id: usize, slot: u8) -> Option<usize> {
    let (ids, count) = select_top_k_enemies(state, tank_id);
    let idx = slot as usize;
    if idx < count {
        Some(ids[idx])
    } else {
        None
    }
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
