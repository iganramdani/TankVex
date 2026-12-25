//! Multi-Discrete 4-head Action Space v1.1 + Physical Legality Fire Mask Reasons.

pub const AIM_TOLERANCE_BRADS: i32 = 455; // ~2.5 deg fixed physical constant

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TankAction {
    pub move_dir: u8,    // 0..7 egocentric 45 deg steps, 8 = Stop
    pub speed_level: u8, // 0 = 35%, 1 = 65%, 2 = 100%
    pub target_slot: u8, // 0..9 stable enemy_id, 10 = Scan Front, 11 = Hold Turret
    pub fire_cmd: u8,    // 0 = Hold, 1 = Fire
}

impl Default for TankAction {
    fn default() -> Self {
        Self {
            move_dir: 8,
            speed_level: 0,
            target_slot: 11,
            fire_cmd: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireMaskReason {
    Legal,
    Reloading,
    NoAmmo,
    GunDisabled,
    AimErrorExceeded,
}
