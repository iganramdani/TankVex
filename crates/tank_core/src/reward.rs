//! Locked M4 Reward Accounting (Elimination +1/-1, Timeout +0.6/-0.6, HP w=0.20, FF cap -0.15).

use crate::armor::tank_combat_power;
use crate::class_table::spec_for;
use crate::state::WorldState;

pub const REWARD_ELIM_WIN: f32 = 1.0;
pub const REWARD_TIMEOUT_WIN: f32 = 0.6;
pub const W_HP_SHAPING: f32 = 0.20;
pub const FF_SAFETY_CAP: f32 = 0.15;

#[inline]
pub fn hp_delta_reward(enemy_hp_lost: i32, ally_hp_lost: i32, team_initial_hp: i32) -> f32 {
    if team_initial_hp <= 0 {
        return 0.0;
    }
    let raw = W_HP_SHAPING * ((enemy_hp_lost - ally_hp_lost) as f32) / (team_initial_hp as f32);
    raw.clamp(-W_HP_SHAPING, W_HP_SHAPING)
}

/// Pure integer Surviving Combat Power sum for `team` (deterministic across x86_64/ARM64).
pub fn team_combat_power(state: &WorldState, team: u8) -> i64 {
    let mut sum = 0i64;
    for i in 0..state.active_tanks {
        if state.team[i] == team && state.alive[i] && !state.disabled[i] {
            let spec = spec_for(state.class[i]);
            sum += tank_combat_power(spec, state.hp[i], state.ammo[i]);
        }
    }
    sum
}
