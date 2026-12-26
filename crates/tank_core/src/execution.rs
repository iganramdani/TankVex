//! Strictly physical execution layer (Zero tactical decisions).

use crate::action::{FireMaskReason, AIM_TOLERANCE_BRADS};
use crate::fixed::angle_diff_brads;
use crate::state::WorldState;

#[inline]
pub fn slew_toward(current: u16, target: u16, max_step: i32) -> u16 {
    let diff = angle_diff_brads(target, current);
    if diff.abs() <= max_step {
        target
    } else if diff > 0 {
        current.wrapping_add(max_step as u16)
    } else {
        current.wrapping_sub(max_step as u16)
    }
}

#[inline]
pub fn check_fire_legality(
    state: &WorldState,
    tank_id: usize,
    aim_error_brads: i32,
) -> FireMaskReason {
    if state.gun_disabled(tank_id) {
        FireMaskReason::GunDisabled
    } else if state.ammo[tank_id] == 0 {
        FireMaskReason::NoAmmo
    } else if state.reload_ticks[tank_id] > 0 {
        FireMaskReason::Reloading
    } else if aim_error_brads.abs() > AIM_TOLERANCE_BRADS {
        FireMaskReason::AimErrorExceeded
    } else {
        FireMaskReason::Legal
    }
}
