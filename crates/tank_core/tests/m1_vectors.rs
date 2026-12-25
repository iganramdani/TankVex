//! M1 Contract Test Vectors (Blueprint v1.1 + v1.2 LOCKED + Tankvex M1 Contract).

use tank_core::action::TankAction;
use tank_core::armor::{compute_pen_x800, resolve_hit, tank_combat_power, HitSector, ShellOutcome};
use tank_core::class_table::{spec_for, TankClass};
use tank_core::fixed::RICOCHET_BRADS;
use tank_core::map::MapGrid;
use tank_core::observation::{ALLY_TOKEN_DIM, ENEMY_TOKEN_DIM, GLOBAL_DIM, SELF_DIM};
use tank_core::physics::step_world;
use tank_core::projectile::{swept_segment_vs_obb, Projectile};
use tank_core::state::WorldState;

#[test]
fn test_armor_and_pen_x800_vectors() {
    let light = spec_for(TankClass::Light);
    let medium = spec_for(TankClass::Medium);
    let heavy = spec_for(TankClass::Heavy);

    // Light vs Medium frontal at 100 m: 88000 > 88000 is false -> NonPenetration
    let lm = resolve_hit(light, medium, HitSector::Front, 0, 100);
    assert_eq!(lm.pen_x800, 88_000);
    assert_eq!(lm.effective_armor_mm, 110);
    assert_eq!(lm.outcome, ShellOutcome::NonPenetration);

    // Heavy vs Heavy frontal: pen at 100 m & 126 m, non-pen at 127 m & 300 m
    assert_eq!(compute_pen_x800(heavy, 100), 148_000);
    assert_eq!(resolve_hit(heavy, heavy, HitSector::Front, 0, 100).outcome, ShellOutcome::Penetration);
    assert_eq!(resolve_hit(heavy, heavy, HitSector::Front, 0, 126).outcome, ShellOutcome::Penetration);
    assert_eq!(resolve_hit(heavy, heavy, HitSector::Front, 0, 127).outcome, ShellOutcome::NonPenetration);
    assert_eq!(resolve_hit(heavy, heavy, HitSector::Front, 0, 300).outcome, ShellOutcome::NonPenetration);

    // Ricochet at >= RICOCHET_BRADS (70 deg) unless overmatch (caliber >= 3 * base_armor)
    assert_eq!(resolve_hit(heavy, heavy, HitSector::Front, RICOCHET_BRADS, 100).outcome, ShellOutcome::Ricochet);
    // Heavy 120 mm vs Light rear 25 mm -> 120 >= 75 overmatch -> NO ricochet at 70 deg!
    assert_eq!(resolve_hit(heavy, light, HitSector::Rear, RICOCHET_BRADS, 100).outcome, ShellOutcome::Penetration);
}

#[test]
fn test_ttk_vectors() {
    let light = spec_for(TankClass::Light);
    let medium = spec_for(TankClass::Medium);
    let heavy = spec_for(TankClass::Heavy);

    // Medium vs Light: alpha 220, HP 650 -> ceil = 3 hits, reload 7 s, first shot t=0 -> 14 s
    let hits_ml = (light.hp_max + medium.alpha_damage - 1) / medium.alpha_damage;
    assert_eq!(hits_ml, 3);
    assert_eq!((hits_ml - 1) * (medium.reload_ticks as i32 / 30), 14);

    // Heavy vs Heavy side/rear: alpha 340, HP 1300 -> ceil = 4 hits, reload 10 s -> 30 s
    let hits_hh = (heavy.hp_max + heavy.alpha_damage - 1) / heavy.alpha_damage;
    assert_eq!(hits_hh, 4);
    assert_eq!((hits_hh - 1) * (heavy.reload_ticks as i32 / 30), 30);
}

#[test]
fn test_swept_projectile_no_tunneling_vs_light_obb() {
    let light = spec_for(TankClass::Light);
    let mut p = Projectile::spawn(0, 0, TankClass::Medium, 100_000, 100_000, 0);
    let (x0, y0, x1, y1) = p.advance_tick(); // ~26,666 mm step
    // Place Light tank (6,200 mm long) right in the middle of the 26.6 m tick step
    let hit = swept_segment_vs_obb(
        x0,
        y0,
        x1,
        y1,
        113_000,
        100_000,
        0,
        light.half_length_mm as i64,
        light.half_width_mm as i64,
    );
    assert!(hit.is_some(), "AP shell tunneled through 6.2 m Light OBB!");
}

#[test]
fn test_observation_dims_and_combat_power() {
    assert_eq!(SELF_DIM, 24);
    assert_eq!(ALLY_TOKEN_DIM, 15);
    assert_eq!(ENEMY_TOKEN_DIM, 17);
    assert_eq!(GLOBAL_DIM, 7);

    let heavy = spec_for(TankClass::Heavy);
    assert_eq!(tank_combat_power(heavy, heavy.hp_max, 4), 20_000);
    assert_eq!(tank_combat_power(heavy, heavy.hp_max, 26), 20_000); // saturates at 4 shells
    assert_eq!(tank_combat_power(heavy, heavy.hp_max, 0), 10_000);
}

#[test]
fn test_map_v1_and_determinism_hash() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).expect("dust_valley_v1.json must pass M1 validator");

    let run = || {
        let mut s = WorldState::new(1337);
        s.spawn_tank(0, TankClass::Heavy, 450_000, 200_000, 16_384);
        s.spawn_tank(1, TankClass::Heavy, 450_000, 320_000, 49_152);
        let acts = [
            TankAction { move_dir: 0, speed_level: 1, target_slot: 0, fire_cmd: 1 },
            TankAction { move_dir: 0, speed_level: 1, target_slot: 0, fire_cmd: 1 },
        ];
        for _ in 0..300 {
            step_world(&mut s, &map, &acts);
        }
        assert_eq!(s.events.overflow_count, 0);
        s.state_hash()
    };

    assert_eq!(run(), run(), "Determinism hash mismatch across identical runs");
}

#[test]
fn test_p0_1_fog_of_war_no_omniscient_turret_aim() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut s = WorldState::new(42);
    // Opposing spawns have blocked LOS via central_ruin
    s.spawn_tank(0, TankClass::Medium, 450_000, 100_000, 0);
    s.spawn_tank(1, TankClass::Medium, 450_000, 900_000, 32_768);
    let initial_turret = s.turret_brads[0];
    let acts = [
        TankAction { move_dir: 8, speed_level: 0, target_slot: 0, fire_cmd: 0 },
        TankAction { move_dir: 8, speed_level: 0, target_slot: 0, fire_cmd: 0 },
    ];
    for _ in 0..10 {
        step_world(&mut s, &map, &acts);
    }
    assert!(!s.enemy_known[0][1], "Unseen enemy behind central_ruin must stay unknown");
    assert_eq!(s.turret_brads[0], initial_turret, "Turret leaked omniscient enemy angle!");
}

#[test]
fn test_p0_2_projectile_swept_terrain_no_tunneling() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    // central_ruin spans x=435_000..565_000, y=470_000..530_000 (60m thick); test thin 5m blocker segment
    let t = map.swept_segment_first_blocker_t_q15(450_000, 465_000, 450_000, 491_000);
    assert!(t.is_some(), "Swept terrain raycast must catch blocker along 26 m step");
}

#[test]
fn test_p0_3_left_and_right_side_plate_normals_symmetric() {
    let heavy = spec_for(TankClass::Heavy);
    // Tank facing +X (hull_brads = 0): +Y is left side (+16384), -Y is right side (+49152)
    let hit_left = swept_segment_vs_obb(
        0, 20_000, 0, 0,
        0, 0, 0,
        heavy.half_length_mm as i64, heavy.half_width_mm as i64,
    ).expect("must hit +Y side");
    let hit_right = swept_segment_vs_obb(
        0, -20_000, 0, 0,
        0, 0, 0,
        heavy.half_length_mm as i64, heavy.half_width_mm as i64,
    ).expect("must hit -Y side");
    assert_eq!(hit_left.sector, HitSector::Side);
    assert_eq!(hit_right.sector, HitSector::Side);
    assert_eq!(hit_left.plate_normal_offset_brads, 16_384);
    assert_eq!(hit_right.plate_normal_offset_brads, 49_152);
}

#[test]
fn test_p0_4_los_cache_pair_invalidation_no_cross_corruption() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut cache = tank_core::los::LosCache::default();
    let mut xs = [0i32; 20];
    let mut ys = [0i32; 20];
    xs[0] = 450_000; ys[0] = 400_000; // south of central_ruin
    xs[1] = 450_000; ys[1] = 600_000; // north of central_ruin (blocked)
    xs[2] = 450_000; ys[2] = 410_000; // clear to tank 0
    cache.sync_tank_cells(3, &xs, &ys);
    assert!(!cache.query_or_update(&map, 0, xs[0], ys[0], 1, xs[1], ys[1], false));
    assert!(cache.query_or_update(&map, 0, xs[0], ys[0], 2, xs[2], ys[2], false));
    // Move tank 0 around central_ruin to open valley x=300_000 where LOS to tank 1 is clear
    xs[0] = 300_000;
    cache.sync_tank_cells(3, &xs, &ys);
    // Query pair (0,2) FIRST, then pair (0,1) — pair (0,1) must NOT stay stale!
    let _ = cache.query_or_update(&map, 0, xs[0], ys[0], 2, xs[2], ys[2], false);
    assert!(
        cache.query_or_update(&map, 0, xs[0], ys[0], 1, xs[1], ys[1], false),
        "Pair (0,1) stayed stale after querying pair (0,2)!"
    );
}

#[test]
fn test_p0_5_last_shell_resolves_before_ammo_zero_disable() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut s = WorldState::new(7);
    s.spawn_tank(0, TankClass::Medium, 300_000, 300_000, 0);
    s.spawn_tank(1, TankClass::Light, 380_000, 300_000, 32_768);
    s.ammo[0] = 1;
    let acts = [
        TankAction { move_dir: 8, speed_level: 0, target_slot: 0, fire_cmd: 1 },
        TankAction { move_dir: 8, speed_level: 0, target_slot: 11, fire_cmd: 0 },
    ];
    step_world(&mut s, &map, &acts);
    assert_eq!(s.ammo[0], 0);
    assert!(!s.disabled[0], "Tank must stay active while its last shell is still in flight!");
    for _ in 0..10 {
        step_world(&mut s, &map, &acts);
    }
    assert!(s.disabled[0], "Tank must become disabled once ammo==0 and last shell resolved");
    assert!(s.hp[1] < spec_for(TankClass::Light).hp_max, "Last shell must have hit target!");
}
