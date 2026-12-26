//! Authoritative Balance Table v1.0 & Physical Tank Dimensions (Blueprint v1.1 LOCKED).

use crate::fixed::Fnv1a64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TankClass {
    Light = 0,
    Medium = 1,
    Heavy = 2,
    Artillery = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassSpec {
    pub class: TankClass,
    pub hp_max: i32,
    pub armor_front_mm: i32,
    pub armor_side_mm: i32,
    pub armor_rear_mm: i32,
    pub slope_pct: i32,
    pub caliber_mm: i32,
    pub pen_100_mm: i32,
    pub pen_900_mm: i32,
    pub alpha_damage: i32,
    pub reload_ticks: u16,
    pub max_speed_mm_s: i32,
    pub view_range_mm: i32,
    pub ammo_max: u16,
    pub half_length_mm: i32,
    pub half_width_mm: i32,
    pub turret_radius_mm: i32,
    pub height_mm: i32,
    pub separation_radius_mm: i32,
    pub hull_turn_brads_s: i32,
    pub turret_turn_brads_s: i32,
    pub class_weight_x10: i64,
}

pub const CLASS_TABLE_VERSION: u32 = 1;

pub const CLASS_SPECS: [ClassSpec; 4] = [
    // Light [v0.1]
    ClassSpec {
        class: TankClass::Light,
        hp_max: 650,
        armor_front_mm: 60,
        armor_side_mm: 35,
        armor_rear_mm: 25,
        slope_pct: 105,
        caliber_mm: 76,
        pen_100_mm: 110,
        pen_900_mm: 85,
        alpha_damage: 140,
        reload_ticks: 150, // 5 s * 30 Hz
        max_speed_mm_s: 16_000,
        view_range_mm: 520_000,
        ammo_max: 36,
        half_length_mm: 3_100,
        half_width_mm: 1_550,
        turret_radius_mm: 1_200,
        height_mm: 2_100,
        separation_radius_mm: 3_500,
        hull_turn_brads_s: 5_461,   // ~30 deg/s
        turret_turn_brads_s: 6_554, // ~36 deg/s
        class_weight_x10: 10,
    },
    // Medium [v0.1]
    ClassSpec {
        class: TankClass::Medium,
        hp_max: 900,
        armor_front_mm: 100,
        armor_side_mm: 55,
        armor_rear_mm: 40,
        slope_pct: 110,
        caliber_mm: 90,
        pen_100_mm: 150,
        pen_900_mm: 120,
        alpha_damage: 220,
        reload_ticks: 210, // 7 s * 30 Hz
        max_speed_mm_s: 13_000,
        view_range_mm: 470_000,
        ammo_max: 32,
        half_length_mm: 3_500,
        half_width_mm: 1_750,
        turret_radius_mm: 1_400,
        height_mm: 2_400,
        separation_radius_mm: 4_000,
        hull_turn_brads_s: 4_369,   // ~24 deg/s
        turret_turn_brads_s: 5_461, // ~30 deg/s
        class_weight_x10: 14,
    },
    // Heavy [v0.1]
    ClassSpec {
        class: TankClass::Heavy,
        hp_max: 1_300,
        armor_front_mm: 160,
        armor_side_mm: 80,
        armor_rear_mm: 55,
        slope_pct: 115,
        caliber_mm: 120,
        pen_100_mm: 185,
        pen_900_mm: 155,
        alpha_damage: 340,
        reload_ticks: 300, // 10 s * 30 Hz
        max_speed_mm_s: 10_000,
        view_range_mm: 430_000,
        ammo_max: 26,
        half_length_mm: 3_800,
        half_width_mm: 1_900,
        turret_radius_mm: 1_600,
        height_mm: 2_700,
        separation_radius_mm: 4_400,
        hull_turn_brads_s: 3_277,   // ~18 deg/s
        turret_turn_brads_s: 4_369, // ~24 deg/s
        class_weight_x10: 20,
    },
    // Artillery [M5 deferred — stats reserved for schema stability]
    ClassSpec {
        class: TankClass::Artillery,
        hp_max: 600,
        armor_front_mm: 45,
        armor_side_mm: 30,
        armor_rear_mm: 25,
        slope_pct: 100,
        caliber_mm: 152,
        pen_100_mm: 0,
        pen_900_mm: 0,
        alpha_damage: 220,
        reload_ticks: 420, // 14 s * 30 Hz
        max_speed_mm_s: 9_000,
        view_range_mm: 400_000,
        ammo_max: 20,
        half_length_mm: 3_600,
        half_width_mm: 1_700,
        turret_radius_mm: 1_300,
        height_mm: 2_500,
        separation_radius_mm: 4_000,
        hull_turn_brads_s: 3_277,
        turret_turn_brads_s: 3_277,
        class_weight_x10: 12,
    },
];

#[inline]
pub const fn spec_for(class: TankClass) -> &'static ClassSpec {
    &CLASS_SPECS[class as usize]
}

pub fn class_table_hash() -> u64 {
    let mut h = Fnv1a64::new();
    h.write_u32(CLASS_TABLE_VERSION);
    for s in &CLASS_SPECS {
        h.write_u8(s.class as u8);
        h.write_i32(s.hp_max);
        h.write_i32(s.armor_front_mm);
        h.write_i32(s.armor_side_mm);
        h.write_i32(s.armor_rear_mm);
        h.write_i32(s.slope_pct);
        h.write_i32(s.caliber_mm);
        h.write_i32(s.pen_100_mm);
        h.write_i32(s.pen_900_mm);
        h.write_i32(s.alpha_damage);
        h.write_u16(s.reload_ticks);
        h.write_i32(s.max_speed_mm_s);
        h.write_i32(s.view_range_mm);
        h.write_u16(s.ammo_max);
        h.write_i32(s.half_length_mm);
        h.write_i32(s.half_width_mm);
        h.write_i32(s.turret_radius_mm);
        h.write_i32(s.height_mm);
        h.write_i32(s.separation_radius_mm);
        h.write_i32(s.hull_turn_brads_s);
        h.write_i32(s.turret_turn_brads_s);
        h.write_i64(s.class_weight_x10);
    }
    h.finish()
}
