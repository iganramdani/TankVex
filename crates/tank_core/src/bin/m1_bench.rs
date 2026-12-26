//! M1.1 + M2 Reproducible Throughput Benchmark Harness (Pure Kernel + RuleBot + ObsBuild).

use std::fs;
use std::time::Instant;
use tank_core::action::TankAction;
use tank_core::class_table::TankClass;
use tank_core::map::MapGrid;
use tank_core::observation::{build_observation, TankObservation};
use tank_core::physics::step_world;
use tank_core::rule_bot::{decide_action, RuleBotPersonality};
use tank_core::state::WorldState;

fn detect_cpu_model() -> String {
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some((_, val)) = line
                .strip_prefix("model name")
                .and_then(|rest| rest.split_once(':'))
            {
                return val.trim().replace(',', ";");
            }
        }
    }
    "unknown".to_string()
}

fn detect_ram_gb() -> u64 {
    if let Ok(text) = fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(kb) = line
                .strip_prefix("MemTotal:")
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|kb_str| kb_str.parse::<u64>().ok())
            {
                return kb / (1024 * 1024);
            }
        }
    }
    0
}

fn spawn_10v10(seed: u64) -> WorldState {
    let mut state = WorldState::new(seed);
    for i in 0..10 {
        let cls = match i % 3 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            _ => TankClass::Heavy,
        };
        state.spawn_tank(0, cls, 150_000 + i * 70_000, 100_000, 16_384);
        state.spawn_tank(1, cls, 850_000 - i * 70_000, 900_000, 49_152);
    }
    state
}

fn main() {
    let map_raw = include_str!("../../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).expect("valid dust_valley_v1.json");

    let cpu_model = detect_cpu_model();
    let ram_gb = detect_ram_gb();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let git_commit = std::env::var("GITHUB_SHA")
        .map(|s| s.chars().take(8).collect::<String>())
        .unwrap_or_else(|_| "local".to_string());

    println!("date_wib,git_commit,blueprint_version,cpu_model,cores,ram_gb,os,rustc_version,build_profile,lto,target_arch,map_id,team_size,policy_type,los_mode,obs_included,ticks,seconds,ticks_per_sec,obs_build_us,ffi_overhead_us,inference_batch20_ms,notes");

    // 1. Pure Rust kernel benchmark (dummy_action, obs_included=false)
    let mut s1 = spawn_10v10(42);
    let dummy_actions = [TankAction {
        move_dir: 0,
        speed_level: 2,
        target_slot: 0,
        fire_cmd: 1,
    }; 20];
    let ticks = 14_400u32;
    let t0 = Instant::now();
    for _ in 0..ticks {
        step_world(&mut s1, &map, &dummy_actions);
    }
    let secs1 = t0.elapsed().as_secs_f64();
    let tps1 = (ticks as f64) / secs1.max(1e-9);
    println!(
        "2026-12-25,{},v1.2-LOCKED,{},{},{},{},stable,release,thin,{},{},10v10,dummy_action,5hz_cache,false,{},{:.4},{:.1},0.0,0,0,hash={:#018x}",
        git_commit,
        cpu_model,
        cores,
        ram_gb,
        std::env::consts::OS,
        std::env::consts::ARCH,
        map.map_id,
        ticks,
        secs1,
        tps1,
        s1.state_hash()
    );

    // 2. Full M2 throughput benchmark (4-personality rule_bot + Zero-GC obs_build at 5 Hz)
    let mut s2 = spawn_10v10(42);
    let mut actions = [TankAction::default(); 20];
    let mut obs_buf: [TankObservation; 20] = std::array::from_fn(|_| TankObservation::default());
    let mut obs_ns_total = 0u128;
    let mut decision_steps = 0u64;

    let mut executed_ticks = 0u32;
    let t1 = Instant::now();
    for tick in 0..ticks {
        if tick % 6 == 0 {
            let to0 = Instant::now();
            for (i, ob) in obs_buf.iter_mut().enumerate().take(s2.active_tanks) {
                build_observation(&s2, &map, i, 2.0, 1.0, ob);
            }
            obs_ns_total += to0.elapsed().as_nanos();
            decision_steps += 1;

            for (i, act) in actions.iter_mut().enumerate().take(s2.active_tanks) {
                let p = RuleBotPersonality::ALL[(i / 2) % 4];
                *act = decide_action(&s2, &map, i, p);
            }
        }
        step_world(&mut s2, &map, &actions);
        executed_ticks += 1;
        let mut alive0 = 0u8;
        let mut alive1 = 0u8;
        for i in 0..s2.active_tanks {
            if s2.alive[i] && !s2.disabled[i] {
                if s2.team[i] == 0 {
                    alive0 += 1;
                } else {
                    alive1 += 1;
                }
            }
        }
        if alive0 == 0 || alive1 == 0 {
            break;
        }
    }
    let secs2 = t1.elapsed().as_secs_f64();
    let tps2 = (executed_ticks as f64) / secs2.max(1e-9);
    let obs_us = (obs_ns_total as f64 / decision_steps.max(1) as f64) / 1_000.0;
    println!(
        "2026-12-25,{},v1.2-LOCKED,{},{},{},{},stable,release,thin,{},{},10v10,rule_bot_4p,5hz_cache,true,{},{:.4},{:.1},{:.2},0,0,hash={:#018x}",
        git_commit,
        cpu_model,
        cores,
        ram_gb,
        std::env::consts::OS,
        std::env::consts::ARCH,
        map.map_id,
        executed_ticks,
        secs2,
        tps2,
        obs_us,
        s2.state_hash()
    );
}
