//! Deterministic i64 armor angling, ricochet, pen_x800, module disable v0.1, and Combat Power.

use crate::class_table::ClassSpec;
use crate::fixed::{lut_cos_q15, COS_MIN_Q15, RICOCHET_BRADS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HitSector {
    Front = 0,
    Side = 1,
    Rear = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShellOutcome {
    Ricochet = 0,
    NonPenetration = 1,
    Penetration = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HitResolution {
    pub outcome: ShellOutcome,
    pub effective_armor_mm: i64,
    pub pen_x800: i64,
    pub hp_damage: i32,
    pub track_damage: i32,
    pub gun_damage: i32,
}

#[inline]
pub fn base_armor_for_sector(defender: &ClassSpec, sector: HitSector) -> i64 {
    match sector {
        HitSector::Front => defender.armor_front_mm as i64,
        HitSector::Side => defender.armor_side_mm as i64,
        HitSector::Rear => defender.armor_rear_mm as i64,
    }
}

#[inline]
pub fn compute_pen_x800(attacker: &ClassSpec, distance_m: i64) -> i64 {
    let d = distance_m.clamp(100, 900);
    (attacker.pen_100_mm as i64) * 800
        - ((attacker.pen_100_mm - attacker.pen_900_mm) as i64) * (d - 100)
}

#[inline]
pub fn compute_effective_armor_mm(
    base_armor_mm: i64,
    slope_pct: i64,
    impact_angle_brads: u16,
) -> i64 {
    let cos_q15 = lut_cos_q15(impact_angle_brads).max(COS_MIN_Q15) as i64;
    (base_armor_mm * slope_pct * 32_768) / (100 * cos_q15)
}

/// Exact Blueprint v1.2 LOCKED resolution order (pure i64, zero float).
pub fn resolve_hit(
    attacker: &ClassSpec,
    defender: &ClassSpec,
    sector: HitSector,
    impact_angle_brads: u16,
    distance_m: i64,
) -> HitResolution {
    let base_armor = base_armor_for_sector(defender, sector);
    let auto_no_ricochet = (attacker.caliber_mm as i64) >= base_armor * 3;
    let pen_x800 = compute_pen_x800(attacker, distance_m);

    if !auto_no_ricochet && impact_angle_brads >= RICOCHET_BRADS {
        return HitResolution {
            outcome: ShellOutcome::Ricochet,
            effective_armor_mm: 0,
            pen_x800,
            hp_damage: 0,
            track_damage: 0,
            gun_damage: 0,
        };
    }

    let eff_armor =
        compute_effective_armor_mm(base_armor, defender.slope_pct as i64, impact_angle_brads);
    let penetrated = pen_x800 > eff_armor * 800;

    let track_damage = if sector == HitSector::Side {
        (attacker.alpha_damage * 50) / 100
    } else {
        0
    };

    if penetrated {
        let gun_damage = if sector == HitSector::Front {
            (attacker.alpha_damage * 35) / 100
        } else {
            0
        };
        HitResolution {
            outcome: ShellOutcome::Penetration,
            effective_armor_mm: eff_armor,
            pen_x800,
            hp_damage: attacker.alpha_damage,
            track_damage,
            gun_damage,
        }
    } else {
        HitResolution {
            outcome: ShellOutcome::NonPenetration,
            effective_armor_mm: eff_armor,
            pen_x800,
            hp_damage: 0,
            track_damage,
            gun_damage: 0,
        }
    }
}

/// Pure i64 Surviving Combat Power formula (zero float, deterministic across ARM/x86).
#[inline]
pub fn tank_combat_power(spec: &ClassSpec, hp_remaining: i32, ammo_remaining: u16) -> i64 {
    if hp_remaining <= 0 {
        return 0;
    }
    let ammo_num = 4i64 + (ammo_remaining.min(4) as i64);
    (spec.class_weight_x10 * (hp_remaining as i64) * ammo_num * 1000) / ((spec.hp_max as i64) * 8)
}
