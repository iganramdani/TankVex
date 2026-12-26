//! M2 Class-Balance Stress Matrix & 4-Personality Rule Bot Gauntlet (Mirrored Sides + Wilson 95% CI).

use tank_core::action::TankAction;
use tank_core::class_table::TankClass;
use tank_core::event::EventKind;
use tank_core::map::MapGrid;
use tank_core::physics::step_world;
use tank_core::reward::team_combat_power;
use tank_core::rule_bot::{decide_action, RuleBotPersonality};
use tank_core::state::WorldState;

const MAX_TICKS: u32 = 14_400; // 8 min at 30 Hz

struct MatchOutcome {
    winner: Option<u8>, // Some(0), Some(1), None (draw)
    timeout: bool,
    ticks: u32,
    flank_hits: u32,
    total_pens: u32,
}

fn run_2v2_match(
    map: &MapGrid,
    seed: u64,
    team0_classes: [TankClass; 2],
    team1_classes: [TankClass; 2],
    p0: RuleBotPersonality,
    p1: RuleBotPersonality,
) -> MatchOutcome {
    let mut state = WorldState::new(seed);
    let mut t0_spawns: Vec<_> = map.spawns.iter().filter(|s| s.team == 0).collect();
    let mut t1_spawns: Vec<_> = map.spawns.iter().filter(|s| s.team == 1).collect();
    t0_spawns.sort_by_key(|s| s.slot);
    t1_spawns.sort_by_key(|s| s.slot);
    for i in 0..2 {
        let s0 = t0_spawns[i % t0_spawns.len()];
        let s1 = t1_spawns[i % t1_spawns.len()];
        state.spawn_tank(0, team0_classes[i], s0.x_mm, s0.y_mm, s0.heading_brads);
        state.spawn_tank(1, team1_classes[i], s1.x_mm, s1.y_mm, s1.heading_brads);
    }

    let mut actions = [TankAction::default(); 4];
    let mut flank_hits = 0u32;
    let mut total_pens = 0u32;

    for tick in 0..MAX_TICKS {
        if tick % 6 == 0 {
            for (i, act) in actions.iter_mut().enumerate().take(4) {
                let p = if state.team[i] == 0 { p0 } else { p1 };
                *act = decide_action(&state, map, i, p);
            }
        }
        step_world(&mut state, map, &actions);
        for ev in state.events.as_slice() {
            match ev.kind {
                EventKind::FlankHit => {
                    flank_hits += 1;
                    total_pens += 1;
                }
                EventKind::Penetration => {
                    total_pens += 1;
                }
                _ => {}
            }
        }
        let t0_alive = (0..2).any(|i| state.alive[i] && !state.disabled[i]);
        let t1_alive = (2..4).any(|i| state.alive[i] && !state.disabled[i]);
        if !t0_alive || !t1_alive {
            let winner = match (t0_alive, t1_alive) {
                (true, false) => Some(0),
                (false, true) => Some(1),
                _ => None,
            };
            return MatchOutcome {
                winner,
                timeout: false,
                ticks: tick + 1,
                flank_hits,
                total_pens,
            };
        }
    }

    let cp0 = team_combat_power(&state, 0);
    let cp1 = team_combat_power(&state, 1);
    let winner = if cp0 > cp1 {
        Some(0)
    } else if cp1 > cp0 {
        Some(1)
    } else {
        None
    };
    MatchOutcome {
        winner,
        timeout: true,
        ticks: MAX_TICKS,
        flank_hits,
        total_pens,
    }
}

/// Wilson score 95% confidence interval for proportion `wins / n`.
fn wilson_95_ci(wins: f64, n: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.96f64;
    let p = wins / n;
    let denom = 1.0 + (z * z) / n;
    let center = (p + (z * z) / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + (z * z) / (4.0 * n)) / n).sqrt()) / denom;
    ((center - half).max(0.0), (center + half).min(1.0))
}

fn run_mirrored_suite(
    label: &str,
    map: &MapGrid,
    seeds: u64,
    a_cls: [TankClass; 2],
    b_cls: [TankClass; 2],
    a_p: RuleBotPersonality,
    b_p: RuleBotPersonality,
) {
    let mut a_wins = 0.0f64;
    let mut draws = 0u32;
    let mut timeouts = 0u32;
    let mut total_ticks = 0u64;
    let mut flank_hits = 0u64;
    let mut total_pens = 0u64;
    let total_games = seeds * 2;

    for s in 0..seeds {
        // Side 0: A on Team 0 vs B on Team 1
        let m1 = run_2v2_match(map, 1000 + s, a_cls, b_cls, a_p, b_p);
        match m1.winner {
            Some(0) => a_wins += 1.0,
            None => {
                a_wins += 0.5;
                draws += 1;
            }
            _ => {}
        }
        if m1.timeout {
            timeouts += 1;
        }
        total_ticks += m1.ticks as u64;
        flank_hits += m1.flank_hits as u64;
        total_pens += m1.total_pens as u64;

        // Mirrored Side 1: B on Team 0 vs A on Team 1
        let m2 = run_2v2_match(map, 1000 + s, b_cls, a_cls, b_p, a_p);
        match m2.winner {
            Some(1) => a_wins += 1.0,
            None => {
                a_wins += 0.5;
                draws += 1;
            }
            _ => {}
        }
        if m2.timeout {
            timeouts += 1;
        }
        total_ticks += m2.ticks as u64;
        flank_hits += m2.flank_hits as u64;
        total_pens += m2.total_pens as u64;
    }

    let n = total_games as f64;
    let wr = (a_wins / n) * 100.0;
    let (lo, hi) = wilson_95_ci(a_wins, n);
    let avg_s = (total_ticks as f64 / n) / 30.0;
    let flank_pct = if total_pens > 0 {
        (flank_hits as f64 / total_pens as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "{},games={},wr={:.1}%,ci95=[{:.1}%,{:.1}%],draws={},timeouts={},avg_s={:.1},flank_hit={:.1}%",
        label,
        total_games,
        wr,
        lo * 100.0,
        hi * 100.0,
        draws,
        timeouts,
        avg_s,
        flank_pct
    );
}

fn main() {
    let map_raw = include_str!("../../../../assets/maps/dust_valley_v1.json");
    let map = MapGrid::from_json_str(map_raw).expect("valid dust_valley_v1.json");
    let seeds = 10u64; // 10 mirrored pairs = 20 games per matchup

    println!("=== TankVex M2 Class-Balance Stress Matrix & Personality Gauntlet (Mirrored, Wilson 95% CI) ===");
    let lh = [TankClass::Light, TankClass::Heavy];
    let ml = [TankClass::Medium, TankClass::Light];
    let ll = [TankClass::Light, TankClass::Light];
    let mm = [TankClass::Medium, TankClass::Medium];
    let hh = [TankClass::Heavy, TankClass::Heavy];

    // 1. Personality Gauntlet (Heterogeneous Light+Heavy vs Light+Heavy)
    run_mirrored_suite(
        "Gauntlet:Flanker_vs_Brawler(L+H)",
        &map,
        seeds,
        lh,
        lh,
        RuleBotPersonality::Flanker,
        RuleBotPersonality::Brawler,
    );
    run_mirrored_suite(
        "Gauntlet:Defensive_vs_Brawler(L+H)",
        &map,
        seeds,
        lh,
        lh,
        RuleBotPersonality::Defensive,
        RuleBotPersonality::Brawler,
    );
    run_mirrored_suite(
        "Gauntlet:Sniper_vs_Flanker(M+L)",
        &map,
        seeds,
        ml,
        ml,
        RuleBotPersonality::SniperOverwatch,
        RuleBotPersonality::Flanker,
    );

    // 2. Class-Balance Stress Matrix (Testing flank threat vs heavier frontal armor)
    run_mirrored_suite(
        "Balance:Flanker(L+L)_vs_Brawler(M+M)",
        &map,
        seeds,
        ll,
        mm,
        RuleBotPersonality::Flanker,
        RuleBotPersonality::Brawler,
    );
    run_mirrored_suite(
        "Balance:Flanker(M+M)_vs_Brawler(H+H)",
        &map,
        seeds,
        mm,
        hh,
        RuleBotPersonality::Flanker,
        RuleBotPersonality::Brawler,
    );
    run_mirrored_suite(
        "Balance:Flanker(L+H)_vs_Brawler(M+M)",
        &map,
        seeds,
        lh,
        mm,
        RuleBotPersonality::Flanker,
        RuleBotPersonality::Brawler,
    );
}
