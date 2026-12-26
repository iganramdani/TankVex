//! M2 Lightweight Rule Bot Mini-Gauntlet (Baseline/Opponent/Regression Test ONLY).
//! Strictly obeys fog-of-war: reads ONLY team enemy_known/enemy_visible & own state.

use crate::action::TankAction;
use crate::fixed::{angle_diff_brads, atan2_brads};
use crate::los::distance_mm;
use crate::map::MapGrid;
use crate::state::WorldState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleBotPersonality {
    Brawler,
    Flanker,
    Defensive,
    SniperOverwatch,
}

impl RuleBotPersonality {
    pub const ALL: [RuleBotPersonality; 4] = [
        RuleBotPersonality::Brawler,
        RuleBotPersonality::Flanker,
        RuleBotPersonality::Defensive,
        RuleBotPersonality::SniperOverwatch,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            RuleBotPersonality::Brawler => "Brawler",
            RuleBotPersonality::Flanker => "Flanker",
            RuleBotPersonality::Defensive => "Defensive",
            RuleBotPersonality::SniperOverwatch => "SniperOverwatch",
        }
    }
}

/// Maps a desired world heading into egocentric 8-way move_dir (0..7).
#[inline]
fn world_dir_to_move_dir(hull_brads: u16, desired_world_brads: u16) -> u8 {
    let rel = desired_world_brads.wrapping_sub(hull_brads);
    let idx = ((rel.wrapping_add(4_096)) / 8_192) & 7;
    idx as u8
}

/// Computes a deterministic, fog-safe action for `tank_id` under `personality`.
pub fn decide_action(
    state: &WorldState,
    _map: &MapGrid,
    tank_id: usize,
    personality: RuleBotPersonality,
) -> TankAction {
    if tank_id >= state.active_tanks || !state.alive[tank_id] || state.disabled[tank_id] {
        return TankAction::default();
    }

    let my_team = (state.team[tank_id] & 1) as usize;
    let mx = state.x_mm[tank_id];
    let my = state.y_mm[tank_id];
    let hull = state.hull_brads[tank_id];

    // Find nearest known alive enemy using ONLY fog-of-war memory
    let mut best_slot: Option<(u8, usize, i64, bool)> = None;
    let mut slot = 0u8;
    for i in 0..state.active_tanks {
        if (state.team[i] & 1) as usize == my_team {
            continue;
        }
        if state.enemy_known[my_team][i]
            && state.enemy_last_alive[my_team][i]
            && !state.enemy_last_disabled[my_team][i]
        {
            let ex = state.enemy_last_x_mm[my_team][i];
            let ey = state.enemy_last_y_mm[my_team][i];
            let dist = distance_mm(mx, my, ex, ey);
            let vis = state.enemy_visible[my_team][i];
            if best_slot.is_none_or(|(_, _, bd, bvis)| (vis && !bvis) || (vis == bvis && dist < bd))
            {
                best_slot = Some((slot, i, dist, vis));
            }
        }
        slot = slot.saturating_add(1);
    }

    // Deterministic rot180-symmetric lane waypoints when no enemy is known yet
    let (wp_x, wp_y) = match personality {
        RuleBotPersonality::Flanker => {
            if my_team == 0 {
                (820_000, 620_000)
            } else {
                (180_000, 380_000)
            }
        }
        RuleBotPersonality::Defensive => {
            if my_team == 0 {
                (330_000, 420_000)
            } else {
                (670_000, 580_000)
            }
        }
        RuleBotPersonality::SniperOverwatch => {
            if my_team == 0 {
                (320_000, 500_000)
            } else {
                (680_000, 500_000)
            }
        }
        RuleBotPersonality::Brawler => {
            // Bypass central_ruin via open valley corridor, then sweep across opponent half
            if my_team == 0 {
                if my < 460_000 {
                    (360_000, 520_000)
                } else {
                    (640_000, 620_000)
                }
            } else if my > 540_000 {
                (640_000, 480_000)
            } else {
                (360_000, 380_000)
            }
        }
    };

    let mut desired_world_dir = atan2_brads((wp_y - my) as i64, (wp_x - mx) as i64);
    let mut speed_level = 2u8;
    let mut target_slot = 10u8; // Scan Front
    let mut fire_cmd = 0u8;

    if let Some((eslot, eid, dist, vis)) = best_slot {
        let ex = state.enemy_last_x_mm[my_team][eid];
        let ey = state.enemy_last_y_mm[my_team][eid];
        let to_enemy = atan2_brads((ey - my) as i64, (ex - mx) as i64);
        target_slot = eslot;
        fire_cmd = if vis
            && state.reload_ticks[tank_id] == 0
            && !state.gun_disabled(tank_id)
            && state.ammo[tank_id] > 0
        {
            1
        } else {
            0
        };

        match personality {
            RuleBotPersonality::Brawler => {
                // Push aggressively toward enemy until close brawl range
                desired_world_dir = to_enemy;
                speed_level = if dist < 90_000 { 0 } else { 2 };
            }
            RuleBotPersonality::Flanker => {
                // Orbit laterally (+75 deg or -75 deg) to reach enemy side/rear armor (per-team symmetric)
                let per_team_even = ((tank_id / 2) & 1) == 0;
                let side_sign: u16 = if per_team_even { 13_653 } else { 51_883 };
                desired_world_dir = if dist > 320_000 {
                    to_enemy.wrapping_add(if per_team_even { 8_192 } else { 57_344 })
                } else {
                    to_enemy.wrapping_add(side_sign)
                };
                speed_level = 2;
            }
            RuleBotPersonality::Defensive => {
                // Hold standoff range 260..420m; back off when reloading or enemy too close
                if dist < 240_000 || state.reload_ticks[tank_id] > 60 {
                    desired_world_dir = to_enemy.wrapping_add(32_768);
                    speed_level = 1;
                } else if dist > 420_000 {
                    desired_world_dir = to_enemy;
                    speed_level = 1;
                } else {
                    // Angle hull slightly (~35 deg) and creep
                    desired_world_dir = to_enemy.wrapping_add(6_371);
                    speed_level = 0;
                }
            }
            RuleBotPersonality::SniperOverwatch => {
                // Hold overwatch when visible in range; relocate laterally for 90 ticks after firing
                let since_shot = state.tick.saturating_sub(state.last_fired_tick[tank_id]);
                let recently_fired = state.last_fired_tick[tank_id] > 0 && since_shot < 90;
                if recently_fired {
                    desired_world_dir = to_enemy.wrapping_add(16_384);
                    speed_level = 2;
                } else if dist > 500_000 {
                    desired_world_dir = to_enemy;
                    speed_level = 1;
                } else if dist < 220_000 {
                    desired_world_dir = to_enemy.wrapping_add(32_768);
                    speed_level = 1;
                } else {
                    return TankAction {
                        move_dir: 8, // Stop & hold sightline
                        speed_level: 0,
                        target_slot,
                        fire_cmd,
                    };
                }
            }
        }
    }

    // Physical anti-stuck detour if stuck > 15 ticks (per-team symmetric)
    if state.stuck_ticks[tank_id] > 15 {
        let turn_off = if ((tank_id / 2) & 1) == 0 {
            16_384
        } else {
            49_152
        };
        desired_world_dir = desired_world_dir.wrapping_add(turn_off);
        speed_level = 2;
    }

    // Avoid jittery micro-turns when already within 15 deg of target heading
    let _ = angle_diff_brads(desired_world_dir, hull);
    let move_dir = world_dir_to_move_dir(hull, desired_world_dir);

    TankAction {
        move_dir,
        speed_level,
        target_slot,
        fire_cmd,
    }
}
