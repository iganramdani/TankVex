//! M1 Reproducible Throughput Benchmark Harness.

use std::time::Instant;
use tank_core::action::TankAction;
use tank_core::class_table::TankClass;
use tank_core::map::MapGrid;
use tank_core::physics::step_world;
use tank_core::state::WorldState;

fn main() {
    let map_raw = include_str!("../../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).expect("valid dust_valley_v1.json");

    let mut state = WorldState::new(42);
    for i in 0..10 {
        let cls = match i % 3 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            _ => TankClass::Heavy,
        };
        state.spawn_tank(0, cls, 150_000 + i * 70_000, 100_000, 16_384);
        state.spawn_tank(1, cls, 850_000 - i * 70_000, 900_000, 49_152);
    }
    let actions = [TankAction {
        move_dir: 0,
        speed_level: 2,
        target_slot: 0,
        fire_cmd: 1,
    }; 20];

    let ticks = 14_400u32;
    let t0 = Instant::now();
    for _ in 0..ticks {
        step_world(&mut state, &map, &actions);
    }
    let secs = t0.elapsed().as_secs_f64();
    let tps = (ticks as f64) / secs.max(1e-9);

    println!("date_wib,git_commit,blueprint_version,cpu_model,cores,ram_gb,os,rustc_version,build_profile,lto,target_arch,map_id,team_size,policy_type,los_mode,obs_included,ticks,seconds,ticks_per_sec,obs_build_us,ffi_overhead_us,inference_batch20_ms,notes");
    println!(
        "2026-12-25,local,v1.2-LOCKED,unknown,1,0,{},stable,release,thin,{},{},10v10,dummy_action,5hz_cache,false,{},{:.4},{:.1},0,0,0,hash={:#018x}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        map.map_id,
        ticks,
        secs,
        tps,
        state.state_hash()
    );
}
