//! Swept segment projectile integration (i64 micrometers + remainder denom 30) vs Tank OBB.

use crate::armor::HitSector;
use crate::class_table::TankClass;
use crate::fixed::{lut_cos_q15, lut_sin_q15, TICK_RATE_HZ};

pub const AP_SHELL_SPEED_UM_PER_S: i64 = 800_000_000; // 800 m/s in micrometers/s
pub const AP_SHELL_STEP_UM: i64 = AP_SHELL_SPEED_UM_PER_S / (TICK_RATE_HZ as i64); // 26_666_666
pub const AP_SHELL_REM_UM: i64 = AP_SHELL_SPEED_UM_PER_S % (TICK_RATE_HZ as i64); // 20 / 30

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Projectile {
    pub active: bool,
    pub owner_id: u8,
    pub team: u8,
    pub class: TankClass,
    pub x_um: i64,
    pub y_um: i64,
    pub rem_x: i64,
    pub rem_y: i64,
    pub vx_um_s: i64,
    pub vy_um_s: i64,
    pub origin_x_mm: i32,
    pub origin_y_mm: i32,
    pub heading_brads: u16,
    pub ticks_alive: u16,
}

impl Default for Projectile {
    fn default() -> Self {
        Self {
            active: false,
            owner_id: 0,
            team: 0,
            class: TankClass::Medium,
            x_um: 0,
            y_um: 0,
            rem_x: 0,
            rem_y: 0,
            vx_um_s: 0,
            vy_um_s: 0,
            origin_x_mm: 0,
            origin_y_mm: 0,
            heading_brads: 0,
            ticks_alive: 0,
        }
    }
}

impl Projectile {
    pub fn spawn(
        owner_id: u8,
        team: u8,
        class: TankClass,
        x_mm: i32,
        y_mm: i32,
        heading_brads: u16,
    ) -> Self {
        let cos_q15 = lut_cos_q15(heading_brads) as i64;
        let sin_q15 = lut_sin_q15(heading_brads) as i64;
        Self {
            active: true,
            owner_id,
            team,
            class,
            x_um: (x_mm as i64) * 1_000,
            y_um: (y_mm as i64) * 1_000,
            rem_x: 0,
            rem_y: 0,
            vx_um_s: (AP_SHELL_SPEED_UM_PER_S * cos_q15) / 32_768,
            vy_um_s: (AP_SHELL_SPEED_UM_PER_S * sin_q15) / 32_768,
            origin_x_mm: x_mm,
            origin_y_mm: y_mm,
            heading_brads,
            ticks_alive: 0,
        }
    }

    /// Advances projectile 1 tick (30 Hz) with zero cumulative rounding drift.
    /// Returns (prev_x_mm, prev_y_mm, new_x_mm, new_y_mm).
    pub fn advance_tick(&mut self) -> (i64, i64, i64, i64) {
        let prev_x_mm = self.x_um / 1_000;
        let prev_y_mm = self.y_um / 1_000;

        let num_x = self.vx_um_s + self.rem_x;
        let step_x = num_x / (TICK_RATE_HZ as i64);
        self.rem_x = num_x % (TICK_RATE_HZ as i64);
        self.x_um += step_x;

        let num_y = self.vy_um_s + self.rem_y;
        let step_y = num_y / (TICK_RATE_HZ as i64);
        self.rem_y = num_y % (TICK_RATE_HZ as i64);
        self.y_um += step_y;

        self.ticks_alive = self.ticks_alive.saturating_add(1);
        (prev_x_mm, prev_y_mm, self.x_um / 1_000, self.y_um / 1_000)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SweptHit {
    pub t_q15: i64, // 0..=32768 along segment
    pub sector: HitSector,
    pub plate_normal_offset_brads: u16,
}

/// Deterministic integer swept-segment vs oriented bounding box (OBB) intersection.
/// Prevents tunneling when AP shell moves 26.67 m/tick across a 6.2 m Light tank.
#[allow(clippy::too_many_arguments)]
pub fn swept_segment_vs_obb(
    p0_x: i64,
    p0_y: i64,
    p1_x: i64,
    p1_y: i64,
    cx: i64,
    cy: i64,
    hull_brads: u16,
    half_len_mm: i64,
    half_wid_mm: i64,
) -> Option<SweptHit> {
    let cos_q15 = lut_cos_q15(hull_brads) as i64;
    let sin_q15 = lut_sin_q15(hull_brads) as i64;

    // Transform segment endpoints into tank-local frame (forward = +X, right/left = Y)
    let r0x = p0_x - cx;
    let r0y = p0_y - cy;
    let l0x = (r0x * cos_q15 + r0y * sin_q15) / 32_768;
    let l0y = (-r0x * sin_q15 + r0y * cos_q15) / 32_768;

    let r1x = p1_x - cx;
    let r1y = p1_y - cy;
    let l1x = (r1x * cos_q15 + r1y * sin_q15) / 32_768;
    let l1y = (-r1x * sin_q15 + r1y * cos_q15) / 32_768;

    let dx = l1x - l0x;
    let dy = l1y - l0y;

    let mut t_min: i64 = 0;
    let mut t_max: i64 = 32_768;
    let mut hit_axis_x = true;

    // X slab [-half_len_mm, +half_len_mm]
    if dx == 0 {
        if l0x < -half_len_mm || l0x > half_len_mm {
            return None;
        }
    } else {
        let t1 = ((-half_len_mm - l0x) * 32_768) / dx;
        let t2 = ((half_len_mm - l0x) * 32_768) / dx;
        let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        if lo > t_min {
            t_min = lo;
            hit_axis_x = true;
        }
        if hi < t_max {
            t_max = hi;
        }
        if t_min > t_max {
            return None;
        }
    }

    // Y slab [-half_wid_mm, +half_wid_mm]
    if dy == 0 {
        if l0y < -half_wid_mm || l0y > half_wid_mm {
            return None;
        }
    } else {
        let t1 = ((-half_wid_mm - l0y) * 32_768) / dy;
        let t2 = ((half_wid_mm - l0y) * 32_768) / dy;
        let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        if lo > t_min {
            t_min = lo;
            hit_axis_x = false;
        }
        if hi < t_max {
            t_max = hi;
        }
        if t_min > t_max {
            return None;
        }
    }

    let hit_x = l0x + (dx * t_min) / 32_768;
    let hit_y = l0y + (dy * t_min) / 32_768;
    if t_min == 0 {
        hit_axis_x = (l0x.abs() * half_wid_mm) >= (l0y.abs() * half_len_mm);
    }
    let (sector, plate_normal_offset_brads) = if hit_axis_x {
        if hit_x >= 0 {
            (HitSector::Front, 0u16)
        } else {
            (HitSector::Rear, 32_768u16)
        }
    } else if hit_y >= 0 {
        (HitSector::Side, 16_384u16) // +Y local = hull + 90 deg
    } else {
        (HitSector::Side, 49_152u16) // -Y local = hull - 90 deg
    };

    Some(SweptHit {
        t_q15: t_min,
        sector,
        plate_normal_offset_brads,
    })
}
