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
    assert_eq!(
        resolve_hit(heavy, heavy, HitSector::Front, 0, 100).outcome,
        ShellOutcome::Penetration
    );
    assert_eq!(
        resolve_hit(heavy, heavy, HitSector::Front, 0, 126).outcome,
        ShellOutcome::Penetration
    );
    assert_eq!(
        resolve_hit(heavy, heavy, HitSector::Front, 0, 127).outcome,
        ShellOutcome::NonPenetration
    );
    assert_eq!(
        resolve_hit(heavy, heavy, HitSector::Front, 0, 300).outcome,
        ShellOutcome::NonPenetration
    );

    // Ricochet at >= RICOCHET_BRADS (70 deg) unless overmatch (caliber >= 3 * base_armor)
    assert_eq!(
        resolve_hit(heavy, heavy, HitSector::Front, RICOCHET_BRADS, 100).outcome,
        ShellOutcome::Ricochet
    );
    // Heavy 120 mm vs Light rear 25 mm -> 120 >= 75 overmatch -> NO ricochet at 70 deg!
    assert_eq!(
        resolve_hit(heavy, light, HitSector::Rear, RICOCHET_BRADS, 100).outcome,
        ShellOutcome::Penetration
    );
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
    assert_eq!(tank_combat_power(heavy, heavy.crew_max as i32, 4), 20_000);
    assert_eq!(tank_combat_power(heavy, heavy.crew_max as i32, 26), 20_000); // saturates at 4 shells
    assert_eq!(tank_combat_power(heavy, heavy.crew_max as i32, 0), 10_000);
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
            TankAction {
                move_dir: 0,
                speed_level: 1,
                target_slot: 0,
                fire_cmd: 1,
            },
            TankAction {
                move_dir: 0,
                speed_level: 1,
                target_slot: 0,
                fire_cmd: 1,
            },
        ];
        for _ in 0..300 {
            step_world(&mut s, &map, &acts);
        }
        assert_eq!(s.events.overflow_count, 0);
        s.state_hash()
    };

    assert_eq!(
        run(),
        run(),
        "Determinism hash mismatch across identical runs"
    );
}

#[test]
fn test_p0_1_fog_of_war_no_omniscient_turret_aim() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut s = WorldState::new(42);
    // Opposing spawns have blocked LOS via central_ruin (1500m map)
    s.spawn_tank(0, TankClass::Medium, 750_000, 150_000, 0);
    s.spawn_tank(1, TankClass::Medium, 750_000, 1_350_000, 32_768);
    let initial_turret = s.turret_brads[0];
    let acts = [
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 0,
            fire_cmd: 0,
        },
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 0,
            fire_cmd: 0,
        },
    ];
    for _ in 0..10 {
        step_world(&mut s, &map, &acts);
    }
    assert!(
        !s.enemy_known[0][1],
        "Unseen enemy behind central_ruin must stay unknown"
    );
    assert_eq!(
        s.turret_brads[0], initial_turret,
        "Turret leaked omniscient enemy angle!"
    );
}

#[test]
fn test_p0_2_projectile_swept_terrain_no_tunneling() {
    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    // Scaled central_ruin spans x=650_000..850_000, y=705_000..795_000 on 1500m map
    let t = map.swept_segment_first_blocker_t_q15(680_000, 695_000, 680_000, 725_000);
    assert!(
        t.is_some(),
        "Swept terrain raycast must catch blocker along 30 m step"
    );
}

#[test]
fn test_p0_3_left_and_right_side_plate_normals_symmetric() {
    let heavy = spec_for(TankClass::Heavy);
    // Tank facing +X (hull_brads = 0): +Y is left side (+16384), -Y is right side (+49152)
    let hit_left = swept_segment_vs_obb(
        0,
        20_000,
        0,
        0,
        0,
        0,
        0,
        heavy.half_length_mm as i64,
        heavy.half_width_mm as i64,
    )
    .expect("must hit +Y side");
    let hit_right = swept_segment_vs_obb(
        0,
        -20_000,
        0,
        0,
        0,
        0,
        0,
        heavy.half_length_mm as i64,
        heavy.half_width_mm as i64,
    )
    .expect("must hit -Y side");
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
    let mut xs = [0i32; 40];
    let mut ys = [0i32; 40];
    xs[0] = 700_000;
    ys[0] = 600_000; // south of central_ruin
    xs[1] = 700_000;
    ys[1] = 900_000; // north of central_ruin (blocked)
    xs[2] = 700_000;
    ys[2] = 610_000; // clear to tank 0
    cache.sync_tank_cells(3, map.grid_w, map.grid_h, &xs, &ys);
    assert!(!cache.query_or_update(&map, 0, xs[0], ys[0], 1, xs[1], ys[1], false));
    assert!(cache.query_or_update(&map, 0, xs[0], ys[0], 2, xs[2], ys[2], false));
    // Move tank 0 around central_ruin to open valley x=500_000 where LOS to tank 1 is clear
    xs[0] = 500_000;
    cache.sync_tank_cells(3, map.grid_w, map.grid_h, &xs, &ys);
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
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 0,
            fire_cmd: 1,
        },
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 11,
            fire_cmd: 0,
        },
    ];
    step_world(&mut s, &map, &acts);
    assert_eq!(s.ammo[0], 0);
    assert!(
        !s.disabled[0],
        "Tank must stay active while its last shell is still in flight!"
    );
    for _ in 0..10 {
        step_world(&mut s, &map, &acts);
    }
    assert!(
        s.disabled[0],
        "Tank must become disabled once ammo==0 and last shell resolved"
    );
    assert!(
        s.hp[1] < spec_for(TankClass::Light).crew_max as i32,
        "Last shell must have hit target!"
    );
}

#[test]
fn test_m1_1_observation_zero_leak_and_stale_memory() {
    use tank_core::observation::{build_observation, TankObservation};
    let map = MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json"))
        .expect("map");
    let mut s = WorldState::new(77);
    s.spawn_tank(0, TankClass::Light, 200_000, 150_000, 16_384);
    s.spawn_tank(1, TankClass::Heavy, 800_000, 850_000, 49_152);
    let acts = [TankAction::default(); 2];
    step_world(&mut s, &map, &acts);

    let mut obs = TankObservation::default();
    build_observation(&s, &map, 0, 1.0, 0.0, &mut obs);
    assert_eq!(obs.enemy_mask[0], 0, "Unseen enemy must have mask=0");
    assert!(
        obs.enemy_tokens[0].iter().all(|&v| v == 0.0),
        "Unseen enemy token must be zero"
    );
    assert_eq!(obs.global_vec[2], 0.0, "No unseen eliminations leaked");

    // Simulate stale memory (enemy known but currently not visible)
    s.enemy_known[0][1] = true;
    s.enemy_visible[0][1] = false;
    s.enemy_last_x_mm[0][1] = 750_000;
    s.enemy_last_y_mm[0][1] = 800_000;
    s.enemy_memory_age[0][1] = 60;
    build_observation(&s, &map, 0, 1.0, 0.0, &mut obs);
    assert_eq!(obs.enemy_mask[0], 1, "Known enemy must have mask=1");
    assert_eq!(
        obs.enemy_tokens[0][3], 0.0,
        "visible_now must be 0.0 for stale memory"
    );
    assert!(
        obs.enemy_tokens[0][4] > 0.0,
        "memory_age must be > 0 for stale memory"
    );
    assert_eq!(
        obs.enemy_tokens[0][5], 0.0,
        "Stale memory must not leak live enemy HP"
    );

    // P1 regression: enemy dies/disables out of LOS -> stale memory must NOT leak live alive/disabled
    s.alive[1] = false;
    s.disabled[1] = true;
    build_observation(&s, &map, 0, 1.0, 0.0, &mut obs);
    assert_eq!(
        obs.enemy_tokens[0][10], 1.0,
        "Stale enemy must still read last-known alive=1.0"
    );
    assert_eq!(
        obs.enemy_tokens[0][11], 0.0,
        "Stale enemy must still read last-known disabled=0.0"
    );
    assert_eq!(
        obs.global_vec[2], 0.0,
        "Out-of-LOS kill must not leak into known_elim_enemies"
    );
    let bot_act = tank_core::rule_bot::decide_action(
        &s,
        &map,
        0,
        tank_core::rule_bot::RuleBotPersonality::Brawler,
    );
    assert_eq!(
        bot_act.target_slot, 0,
        "RuleBot must not read live alive/disabled on stale enemy"
    );
}

#[test]
fn test_m2_all_four_rule_bot_personalities_complete_without_collapse() {
    use tank_core::rule_bot::{decide_action, RuleBotPersonality};
    let map = MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json"))
        .expect("map");
    for &p in &RuleBotPersonality::ALL {
        let run_once = || {
            let mut s = WorldState::new(303);
            s.spawn_tank(0, TankClass::Light, 220_000, 140_000, 16_384);
            s.spawn_tank(0, TankClass::Heavy, 320_000, 140_000, 16_384);
            s.spawn_tank(1, TankClass::Light, 780_000, 860_000, 49_152);
            s.spawn_tank(1, TankClass::Heavy, 680_000, 860_000, 49_152);
            let mut acts = [TankAction::default(); 4];
            for tick in 0..300u32 {
                if tick % 6 == 0 {
                    for (i, a) in acts.iter_mut().enumerate() {
                        *a = decide_action(&s, &map, i, p);
                    }
                }
                step_world(&mut s, &map, &acts);
            }
            (s.state_hash(), s.x_mm[0], s.y_mm[0])
        };
        let r1 = run_once();
        let r2 = run_once();
        assert_eq!(r1, r2, "RuleBot {:?} must be 100% deterministic", p);
        assert!(
            r1.1 != 220_000 || r1.2 != 140_000,
            "RuleBot {:?} must move from spawn without immediate stall",
            p
        );
    }
}

#[test]
fn test_stuck_ticks_semantics_reset_on_stop_and_track_disabled() {
    use tank_core::observation::{build_observation, TankObservation};
    let map = MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json"))
        .expect("map");
    let mut s = WorldState::new(77);
    // Spawn two tanks nose-to-nose so tank 0 is immediately blocked when driving forward (hull=0 -> +X)
    s.spawn_tank(0, TankClass::Heavy, 200_000, 200_000, 0);
    s.spawn_tank(0, TankClass::Heavy, 206_000, 200_000, 0);

    let push_acts = [
        TankAction {
            move_dir: 0,
            speed_level: 2,
            target_slot: 10,
            fire_cmd: 0,
        },
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 10,
            fire_cmd: 0,
        },
    ];
    for _ in 0..30 {
        step_world(&mut s, &map, &push_acts);
    }
    assert!(
        s.stuck_ticks[0] >= 25,
        "Expected attempted blocked movement to accumulate stuck_ticks, got {}",
        s.stuck_ticks[0]
    );
    let mut obs = TankObservation::default();
    build_observation(&s, &map, 0, 2.0, 1.0, &mut obs);
    assert!(
        obs.self_vec[16] > 0.5,
        "Expected sv[16] > 0.5 while actively stuck"
    );

    // Intentional stop (move_dir == 8) must reset stuck_ticks and sv[16] immediately
    let stop_acts = [
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 10,
            fire_cmd: 0,
        },
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 10,
            fire_cmd: 0,
        },
    ];
    step_world(&mut s, &map, &stop_acts);
    assert_eq!(
        s.stuck_ticks[0], 0,
        "Intentional stop must reset stuck_ticks"
    );
    build_observation(&s, &map, 0, 2.0, 1.0, &mut obs);
    assert_eq!(
        obs.self_vec[16], 0.0,
        "sv[16] must be 0.0 after intentional stop"
    );

    // Re-accumulate stuck_ticks, then disable tracks -> must reset stuck_ticks to 0
    for _ in 0..25 {
        step_world(&mut s, &map, &push_acts);
    }
    assert!(s.stuck_ticks[0] >= 20);
    s.engine_lock_ticks[0] = 30;
    step_world(&mut s, &map, &push_acts);
    assert_eq!(
        s.stuck_ticks[0], 0,
        "Track-disabled tank not attempting valid movement must reset stuck_ticks"
    );
}

#[test]
fn test_batch_a_aim_error_abs_and_valid_target_fire() {
    use tank_core::action::FireMaskReason;
    use tank_core::execution::check_fire_legality;

    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut s = WorldState::new(11);
    s.spawn_tank(0, TankClass::Medium, 300_000, 300_000, 0);
    s.spawn_tank(1, TankClass::Light, 380_000, 300_000, 32_768);

    assert_eq!(
        check_fire_legality(&s, 0, -5_000),
        FireMaskReason::AimErrorExceeded
    );
    assert_eq!(check_fire_legality(&s, 0, -100), FireMaskReason::Legal);

    let ammo_before = s.ammo[0];
    let acts = [
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 10,
            fire_cmd: 1,
        },
        TankAction::default(),
    ];
    step_world(&mut s, &map, &acts);
    assert_eq!(
        s.ammo[0], ammo_before,
        "Blind fire on ScanFront must be blocked"
    );
}

#[test]
fn test_batch_a_friendly_fire_emit_and_disabled_hit_ignored() {
    use tank_core::event::EventKind;
    use tank_core::projectile::Projectile;

    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    let mut s = WorldState::new(12);
    s.spawn_tank(0, TankClass::Medium, 300_000, 300_000, 0);
    s.spawn_tank(0, TankClass::Light, 310_000, 300_000, 0);
    s.projectiles[0] = Projectile::spawn(0, 0, TankClass::Medium, 300_000, 300_000, 0);
    step_world(&mut s, &map, &[TankAction::default(); 2]);
    assert!(
        s.events
            .as_slice()
            .iter()
            .any(|e| e.kind == EventKind::FriendlyFire && e.actor_id == 0 && e.target_id == 1),
        "FriendlyFire event must be emitted when hitting teammate"
    );

    let mut s2 = WorldState::new(13);
    s2.spawn_tank(0, TankClass::Medium, 300_000, 300_000, 0);
    s2.spawn_tank(1, TankClass::Light, 310_000, 300_000, 32_768);
    s2.disabled[1] = true;
    s2.projectiles[0] = Projectile::spawn(0, 0, TankClass::Medium, 300_000, 300_000, 0);
    step_world(&mut s2, &map, &[TankAction::default(); 2]);
    assert!(
        s2.projectiles[0].active,
        "Projectile should pass through already-disabled tank without hitting it"
    );
}

#[test]
fn test_batch_a_hash_completeness_and_rulebot_fire_legality() {
    use tank_core::class_table::class_table_hash;
    use tank_core::projectile::Projectile;
    use tank_core::rule_bot::{decide_action, RuleBotPersonality};

    let map_raw = include_str!("../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).unwrap();
    assert_ne!(class_table_hash(), 0);

    let mut s = WorldState::new(14);
    s.spawn_tank(0, TankClass::Medium, 300_000, 300_000, 0);
    s.spawn_tank(1, TankClass::Light, 380_000, 300_000, 32_768);
    let h0 = s.state_hash();
    s.fired_this_tick[0] = true;
    assert_ne!(
        s.state_hash(),
        h0,
        "state_hash must include fired_this_tick"
    );
    s.fired_this_tick[0] = false;

    s.projectiles[0] = Projectile::spawn(0, 0, TankClass::Medium, 300_000, 300_000, 0);
    let hp0 = s.state_hash();
    s.projectiles[0].owner_id = 1;
    assert_ne!(
        s.state_hash(),
        hp0,
        "state_hash must include projectile owner_id"
    );

    s.enemy_visible[0][1] = true;
    s.enemy_known[0][1] = true;
    s.enemy_last_x_mm[0][1] = 380_000;
    s.enemy_last_y_mm[0][1] = 300_000;
    s.enemy_last_alive[0][1] = true;
    s.reload_ticks[0] = 30;
    let act = decide_action(&s, &map, 0, RuleBotPersonality::Brawler);
    assert_eq!(
        act.fire_cmd, 0,
        "RuleBot must not emit fire_cmd=1 while reloading"
    );
}

#[test]
fn test_batch_b_obs_v1_3_continuous_probes_rot180_and_timing() {
    use tank_core::observation::{build_observation, TankObservation};
    let map = MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json"))
        .expect("valid map");
    let mut state = WorldState::new(77);
    let t0 = state.spawn_tank(0, TankClass::Medium, 225_000, 150_000, 16_384);
    let t1 = state.spawn_tank(1, TankClass::Medium, 1_275_000, 1_350_000, 49_152);
    let mut ob0 = TankObservation::default();
    let mut ob1 = TankObservation::default();
    build_observation(&state, &map, t0, 2.0, 1.0, &mut ob0);
    build_observation(&state, &map, t1, 2.0, 1.0, &mut ob1);

    // Team-1 rot180 normalization: mirrored spawns produce identical canonical pose & team bit 0.0
    for k in 0..6 {
        assert!(
            (ob0.self_vec[k] - ob1.self_vec[k]).abs() < 1e-4,
            "rot180 mismatch at self_vec[{k}]: {} vs {}",
            ob0.self_vec[k],
            ob1.self_vec[k]
        );
    }
    assert_eq!(ob0.self_vec[23], 0.0);
    assert_eq!(ob1.self_vec[23], 0.0);
    // Timing cleanup: before first shot, ticks_since_shot is saturated at 1.0
    assert_eq!(ob0.self_vec[18], 1.0);
    // Continuous terrain probes in [0.0, 1.0]
    for &p in &ob0.terrain_probes {
        assert!((0.0..=1.0).contains(&p), "probe out of [0,1]: {p}");
    }
}

#[test]
fn test_batch_b_atan2_precision_obb_t0_and_event_priority() {
    use tank_core::event::{EventKind, EventRing, SimEvent, EVENT_RING_CAP};
    use tank_core::fixed::{angle_diff_brads, atan2_brads};
    use tank_core::projectile::swept_segment_vs_obb;

    // 1. atan2_brads max error <= 8 brads (< 0.05 deg) across 360 degrees
    for deg in 0..360 {
        let rad = (deg as f64).to_radians();
        let dx = (rad.cos() * 100_000.0).round() as i64;
        let dy = (rad.sin() * 100_000.0).round() as i64;
        let got = atan2_brads(dy, dx);
        let expected = ((deg as f64) * 65_536.0 / 360.0).round() as u16;
        let err = angle_diff_brads(got, expected).abs();
        assert!(err <= 8, "atan2_brads error {err} brads at {deg} deg");
    }

    // 2. swept_segment_vs_obb t_min == 0 (origin inside OBB near side wall -> HitSector::Side)
    let hit = swept_segment_vs_obb(0, 1_500, 0, -1_500, 0, 0, 0, 3_500, 1_600).expect("hit");
    assert_eq!(hit.t_q15, 0);
    assert_eq!(hit.sector, HitSector::Side);

    // 3. EventRing priority eviction: FriendlyFire evicts FirstContact when full
    let mut ring = EventRing::default();
    for i in 0..EVENT_RING_CAP {
        ring.push(SimEvent {
            kind: EventKind::FirstContact,
            tick: i as u32,
            actor_id: 0,
            target_id: 1,
            value: 0,
        });
    }
    ring.push(SimEvent {
        kind: EventKind::FriendlyFire,
        tick: 999,
        actor_id: 0,
        target_id: 2,
        value: 50,
    });
    assert!(
        ring.as_slice()
            .iter()
            .any(|e| e.kind == EventKind::FriendlyFire),
        "High-priority FriendlyFire must evict lower-priority FirstContact"
    );
}

#[test]
fn test_idle_exposure_45s_and_anti_dithering_reset() {
    let map =
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap();
    let mut state = WorldState::new(9001);
    // Spawn two tanks far apart (behind central ridge, no LOS)
    let a = state.spawn_tank(0, TankClass::Medium, 225_000, 225_000, 0);
    let b = state.spawn_tank(1, TankClass::Medium, 1_275_000, 1_275_000, 32_768);
    let hold = [TankAction::default(); 2];

    // 1. Micro-wiggle (< 25m) must NOT reset idle_ticks
    for _ in 0..100 {
        step_world(&mut state, &map, &hold);
    }
    assert_eq!(state.idle_ticks[a], 100);
    state.x_mm[a] += 10_000; // +10m (< 25m radius)
    step_world(&mut state, &map, &hold);
    assert_eq!(
        state.idle_ticks[a], 101,
        "10m micro-wiggle must not reset idle_ticks"
    );
    assert!(
        !state.enemy_visible[1][a],
        "Must not be exposed before 1350 ticks"
    );

    // 2. Reaching 1350 ticks (45s at 30 Hz) exposes tank via official spotted pipeline
    for _ in 0..(1_350 - 101) {
        step_world(&mut state, &map, &hold);
    }
    assert_eq!(state.idle_ticks[a], 1_350);
    assert!(
        state.enemy_visible[1][a] && state.enemy_known[1][a],
        "Tank idle for 45s (1350 ticks) must be spotted by opposing team"
    );
    assert!(
        state.enemy_visible[0][b],
        "Opposing idle tank must also be spotted"
    );

    // 3. Moving >= 25m from anchor resets idle_ticks and clears idle exposure
    state.x_mm[a] = state.idle_anchor_x_mm[a] + 25_000;
    step_world(&mut state, &map, &hold);
    assert_eq!(
        state.idle_ticks[a], 0,
        "Displacement >= 25m must reset idle_ticks"
    );
    assert!(
        !state.enemy_visible[1][a],
        "Resetting idle_ticks must clear exposure when out of LOS"
    );
}

#[test]
fn test_war_thunder_dm_guards_a_b_c_and_kill_conditions() {
    use tank_core::event::EventKind;
    use tank_core::state::{BIT_CMDR, BIT_DRIVER, BIT_GUNNER};
    let map =
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap();
    let hold = [TankAction::default(); 2];

    // 1. GUARD_A: Healthy Light fires -> normal reload; after CMDR KO -> +50% reload
    let mut s_a = WorldState::new(7701);
    let light = s_a.spawn_tank(0, TankClass::Light, 200_000, 200_000, 0);
    let _target = s_a.spawn_tank(1, TankClass::Medium, 350_000, 200_000, 32_768);
    let lspec = spec_for(TankClass::Light);
    assert!(!s_a.loader_ko(light));
    let fire_act = [
        TankAction {
            move_dir: 8,
            speed_level: 0,
            target_slot: 0,
            fire_cmd: 1,
        },
        TankAction::default(),
    ];
    step_world(&mut s_a, &map, &fire_act);
    assert_eq!(s_a.reload_ticks[light], lspec.reload_ticks);
    s_a.reload_ticks[light] = 0;
    s_a.crew_mask[light] &= !BIT_CMDR;
    assert!(s_a.loader_ko(light) && s_a.cmdr_ko(light));
    step_world(&mut s_a, &map, &fire_act);
    assert_eq!(s_a.reload_ticks[light], (lspec.reload_ticks * 3) / 2);

    // 2. GUARD_B + GUARD_C: Real rear penetrations -> 1st FPE (fpe 1->0, fire_ticks=180, no instant-kill)
    // -> 2nd rear hit escalates to burnout (150t) -> 3rd rear hit during burnout is no-op -> FireBurnout
    let mut s_b = WorldState::new(7702);
    let atk = s_b.spawn_tank(0, TankClass::Medium, 200_000, 200_000, 0);
    let def = s_b.spawn_tank(1, TankClass::Heavy, 220_000, 200_000, 0);
    s_b.projectiles[0] = Projectile::spawn(atk as u8, 0, TankClass::Medium, 200_000, 200_000, 0);
    step_world(&mut s_b, &map, &hold);
    assert_eq!(
        s_b.fpe_charges[def], 0,
        "GUARD_B: fpe_charges must decrement immediately on 1st fire"
    );
    assert_eq!(s_b.fire_ticks[def], 180);
    assert!(
        s_b.alive[def] && !s_b.disabled[def],
        "GUARD_C: 1st fire must NOT instant-kill"
    );
    assert!(s_b
        .events
        .as_slice()
        .iter()
        .any(|e| e.kind == EventKind::FireStart));

    // 2nd rear penetration while 1st fire active -> escalates to burnout_ticks = 150
    s_b.projectiles[0] = Projectile::spawn(atk as u8, 0, TankClass::Medium, 200_000, 200_000, 0);
    step_world(&mut s_b, &map, &hold);
    assert_eq!(s_b.fire_ticks[def], 0);
    assert_eq!(s_b.burnout_ticks[def], 150);

    // Step 10 ticks, then 3rd rear penetration -> must NOT reset burnout_ticks (stays 140->139)
    for _ in 0..10 {
        step_world(&mut s_b, &map, &hold);
    }
    assert_eq!(s_b.burnout_ticks[def], 140);
    s_b.projectiles[0] = Projectile::spawn(atk as u8, 0, TankClass::Medium, 200_000, 200_000, 0);
    step_world(&mut s_b, &map, &hold);
    assert_eq!(
        s_b.burnout_ticks[def], 139,
        "GUARD_B: hit during burnout must not extend timer"
    );
    for _ in 0..139 {
        step_world(&mut s_b, &map, &hold);
    }
    assert!(!s_b.alive[def] && s_b.hp[def] == 0);
    assert!(s_b
        .events
        .as_slice()
        .iter()
        .any(|e| e.kind == EventKind::FireBurnout));

    // 3. GUARD_C + Front/Side real penetrations: DRIVER 1->0 swap_move_lock, GUNNER 1->0 swap_gun_lock,
    // ammo==0 -> 0% ammo_rack, crew<2 -> CrewKo
    let mut s_c = WorldState::new(7703);
    let atk_c = s_c.spawn_tank(0, TankClass::Heavy, 200_000, 200_000, 0);
    let def_c = s_c.spawn_tank(1, TankClass::Medium, 220_000, 200_000, 32_768);
    s_c.projectiles[0] = Projectile::spawn(atk_c as u8, 0, TankClass::Heavy, 200_000, 200_000, 0);
    step_world(&mut s_c, &map, &hold);
    assert_eq!(s_c.crew_mask[def_c] & BIT_DRIVER, 0);
    assert_eq!(s_c.crew_mask[def_c] & BIT_GUNNER, 0);
    assert_eq!(
        s_c.swap_move_lock_ticks[def_c], 105,
        "DRIVER 1->0 must trigger 105t swap_move_lock"
    );
    assert_eq!(
        s_c.swap_gun_lock_ticks[def_c], 105,
        "GUNNER 1->0 must trigger 105t swap_gun_lock"
    );
    assert_eq!(s_c.hp[def_c], s_c.crew_alive(def_c) as i32);

    // Rotate def_c 90 deg and set ammo=0 so next hit from -X is SIDE hit -> 0% ammo_rack -> CrewKo
    s_c.hull_brads[def_c] = 16_384;
    s_c.ammo[def_c] = 0;
    s_c.projectiles[0] = Projectile::spawn(atk_c as u8, 0, TankClass::Heavy, 200_000, 200_000, 0);
    step_world(&mut s_c, &map, &hold);
    assert_eq!(
        s_c.swap_gun_lock_ticks[def_c], 104,
        "GUARD_C: already-0 GUNNER must NOT re-trigger 105t swap_gun_lock"
    );
    assert!(!s_c.alive[def_c] && s_c.hp[def_c] == 0);
    assert!(s_c
        .events
        .as_slice()
        .iter()
        .any(|e| e.kind == EventKind::CrewKo));
    assert!(!s_c
        .events
        .as_slice()
        .iter()
        .any(|e| e.kind == EventKind::AmmoRackDetonation));
}

#[test]
fn test_recon_radio_ping_defeats_corner_wiggle_after_60s() {
    use tank_core::physics::RECON_NO_COMBAT_TICKS;
    let map =
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap();
    let mut state = WorldState::new(777);
    map.spawn_teams(&mut state, 1, |_| TankClass::Medium);
    state.x_mm[0] = 50_000;
    state.y_mm[0] = 50_000;
    state.x_mm[1] = 1_450_000;
    state.y_mm[1] = 1_450_000;
    state.idle_anchor_x_mm[0] = state.x_mm[0];
    state.idle_anchor_y_mm[0] = state.y_mm[0];
    state.idle_anchor_x_mm[1] = state.x_mm[1];
    state.idle_anchor_y_mm[1] = state.y_mm[1];
    let actions = [TankAction::default(); 2];
    for t in 0..RECON_NO_COMBAT_TICKS {
        // Simulate wiggling >25m every 300 ticks so idle_ticks never reaches 1350
        if t % 300 == 299 {
            state.x_mm[1] = if state.x_mm[1] > 1_400_000 {
                1_360_000
            } else {
                1_450_000
            };
        }
        step_world(&mut state, &map, &actions);
    }
    assert!(
        state.idle_ticks[1] < tank_core::physics::IDLE_EXPOSURE_TICKS,
        "Wiggling tank must keep idle_ticks below IDLE_EXPOSURE_TICKS"
    );
    assert!(
        state.enemy_visible[0][1] && state.enemy_visible[1][0],
        "Recon Radio Ping must expose both teams after RECON_NO_COMBAT_TICKS with zero combat hits"
    );
}

#[test]
fn test_step16_20v20_top_k_slot_parity() {
    use tank_core::observation::{
        build_observation, select_top_k_allies, select_top_k_enemies, TankObservation,
        MAX_ALLY_SLOTS, MAX_ENEMY_SLOTS,
    };
    use tank_core::physics::find_enemy_by_slot;

    let map =
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap();
    let mut state = WorldState::new(2020);
    map.spawn_teams(&mut state, 20, |i| match i % 3 {
        0 => TankClass::Light,
        1 => TankClass::Medium,
        _ => TankClass::Heavy,
    });
    assert_eq!(state.active_tanks, 40);

    // Mark all 20 Team-1 enemies known to Team 0 with mixed visible/stale/eliminated states
    let mut enemy_idx = 0usize;
    for i in 0..state.active_tanks {
        if state.team[i] == 1 {
            state.enemy_known[0][i] = true;
            state.enemy_last_x_mm[0][i] = state.x_mm[i];
            state.enemy_last_y_mm[0][i] = state.y_mm[i];
            if enemy_idx < 6 {
                state.enemy_visible[0][i] = true;
                state.enemy_last_alive[0][i] = true;
                state.enemy_last_disabled[0][i] = false;
            } else if enemy_idx < 14 {
                state.enemy_visible[0][i] = false;
                state.enemy_last_alive[0][i] = true;
                state.enemy_last_disabled[0][i] = false;
            } else {
                state.enemy_visible[0][i] = false;
                state.enemy_last_alive[0][i] = false;
                state.enemy_last_disabled[0][i] = false;
            }
            enemy_idx += 1;
        }
    }

    let tank0 = 0usize;
    let (ally_ids, ally_cnt) = select_top_k_allies(&state, tank0);
    assert_eq!(ally_cnt, MAX_ALLY_SLOTS);
    assert!(ally_ids
        .iter()
        .all(|&id| id != tank0 && state.team[id] == 0));

    let (enemy_ids, enemy_cnt) = select_top_k_enemies(&state, tank0);
    assert_eq!(enemy_cnt, MAX_ENEMY_SLOTS);

    let mut obs = TankObservation::default();
    build_observation(&state, &map, tank0, 2.0, 1.0, &mut obs);

    for s in 0..MAX_ENEMY_SLOTS {
        let resolved = find_enemy_by_slot(&state, tank0, s as u8);
        assert_eq!(
            resolved,
            Some(enemy_ids[s]),
            "find_enemy_by_slot({s}) must match select_top_k_enemies 1:1"
        );
        assert_eq!(obs.enemy_mask[s], 1);
        let eid = enemy_ids[s];
        let expected_vis = if state.enemy_visible[0][eid] {
            1.0
        } else {
            0.0
        };
        assert_eq!(obs.enemy_tokens[s][3], expected_vis);
        // First 6 slots must be visible alive enemies (rank 0)
        if s < 6 {
            assert_eq!(obs.enemy_tokens[s][3], 1.0);
        }
    }
}

#[test]
fn test_step16_boundary_rough_terrain_speed_cap() {
    let map =
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap();
    let mut s_mid = WorldState::new(301);
    let mut s_edge = WorldState::new(301);
    // Drive +Y (hull=16_384) in open interior vs <30m from left edge (x=15_000)
    s_mid.spawn_tank(0, TankClass::Light, 750_000, 100_000, 16_384);
    s_edge.spawn_tank(0, TankClass::Light, 15_000, 100_000, 16_384);
    let drive = [TankAction {
        move_dir: 0,
        speed_level: 2,
        target_slot: 10,
        fire_cmd: 0,
    }];
    let init_hp = s_edge.hp[0];
    for _ in 0..60 {
        step_world(&mut s_mid, &map, &drive);
        step_world(&mut s_edge, &map, &drive);
    }
    let spec = spec_for(TankClass::Light);
    let expected_edge_cap = (spec.max_speed_mm_s * 100 * 55) / 10_000;
    assert_eq!(s_mid.speed_mm_s[0], spec.max_speed_mm_s);
    assert_eq!(s_edge.speed_mm_s[0], expected_edge_cap);
    assert_eq!(
        s_edge.hp[0], init_hp,
        "Boundary rough terrain must cause zero damage"
    );
}

#[test]
fn test_step16_procedural_map_determinism_and_dynamic_3000m_smoke() {
    use tank_core::map::{CELL_BLOCKER, CELL_FOREST};

    // 1. Determinism + validity across 20 seeds at 1500m
    for seed in 0..20u64 {
        let m1 = MapGrid::generate_procedural(seed, 1_500_000, 1_500_000);
        let m2 = MapGrid::generate_procedural(seed, 1_500_000, 1_500_000);
        assert_eq!(m1.width_mm, 1_500_000);
        assert_eq!(m1.height_mm, 1_500_000);
        assert_eq!(m1.grid_w, 300);
        assert_eq!(m1.grid_h, 300);
        assert_eq!(
            m1.cells, m2.cells,
            "Procedural map seed {seed} not deterministic"
        );
        assert_eq!(m1.spawns.len(), 40);
    }

    // 2. Dynamic 3000m x 3000m map smoke test (validate_and_build + step_world + paint_circle_mm)
    let mut big_map = MapGrid::generate_procedural(999, 3_000_000, 3_000_000);
    assert_eq!(big_map.width_mm, 3_000_000);
    assert_eq!(big_map.grid_w, 600);
    assert_eq!(big_map.cells.len(), 600 * 600);

    // Sandbox brush paint + clear
    big_map.paint_circle_mm(
        1_000_000,
        1_000_000,
        20_000,
        CELL_FOREST | CELL_BLOCKER,
        false,
    );
    assert_ne!(
        big_map.cell_flags(200, 200) & (CELL_FOREST | CELL_BLOCKER),
        0
    );
    big_map.paint_circle_mm(1_000_000, 1_000_000, 20_000, CELL_BLOCKER, true);
    assert_eq!(big_map.cell_flags(200, 200) & CELL_BLOCKER, 0);
    assert_ne!(big_map.cell_flags(200, 200) & CELL_FOREST, 0);

    let mut state = WorldState::new(3000);
    big_map.spawn_teams(&mut state, 20, |_| TankClass::Medium);
    let acts = [TankAction {
        move_dir: 0,
        speed_level: 2,
        target_slot: 10,
        fire_cmd: 0,
    }; 40];
    for _ in 0..30 {
        step_world(&mut state, &big_map, &acts);
    }
    assert_eq!(state.active_tanks, 40);
    assert_eq!(state.tick, 30);
}

#[test]
fn test_step16_1500m_rot180_observation_canonicalization() {
    use tank_core::observation::{build_observation, TankObservation};
    let maps = [
        MapGrid::from_json_str(include_str!("../../../assets/maps/dust_valley_v1.json")).unwrap(),
        MapGrid::from_json_str(include_str!(
            "../../../assets/maps/dust_valley_v1_var1.json"
        ))
        .unwrap(),
        MapGrid::from_json_str(include_str!(
            "../../../assets/maps/dust_valley_v1_var2.json"
        ))
        .unwrap(),
        MapGrid::generate_procedural(42, 1_500_000, 1_500_000),
    ];
    for map in &maps {
        let mut s = WorldState::new(1500);
        map.spawn_teams(&mut s, 20, |_| TankClass::Medium);
        let mut ob0 = TankObservation::default();
        let mut ob1 = TankObservation::default();
        build_observation(&s, map, 0, 2.0, 1.0, &mut ob0);
        build_observation(&s, map, 1, 2.0, 1.0, &mut ob1);
        for k in 0..6 {
            assert!(
                (ob0.self_vec[k] - ob1.self_vec[k]).abs() < 1e-4,
                "1500m rot180 mismatch on {} at self_vec[{k}]: {} vs {}",
                map.map_id,
                ob0.self_vec[k],
                ob1.self_vec[k]
            );
        }
        for p in 0..16 {
            assert!(
                (ob0.terrain_probes[p] - ob1.terrain_probes[p]).abs() < 1e-4,
                "1500m rot180 terrain probe mismatch on {} at [{p}]",
                map.map_id
            );
        }
    }
}
