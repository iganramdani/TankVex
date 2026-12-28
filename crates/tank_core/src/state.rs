//! Zero-GC fixed-capacity SoA WorldState (100 tanks, 256 projectiles, 128 events).

use crate::class_table::{spec_for, TankClass};
use crate::event::EventRing;
use crate::fixed::Fnv1a64;
use crate::los::LosCache;
use crate::projectile::Projectile;
use crate::rng::RngStreams;

pub const MAX_TANKS: usize = 100;
pub const MAX_PROJECTILES: usize = 256;

pub const BIT_DRIVER: u8 = 1 << 0;
pub const BIT_GUNNER: u8 = 1 << 1;
pub const BIT_LOADER: u8 = 1 << 2;
pub const BIT_CMDR: u8 = 1 << 3;
pub const BIT_BOW: u8 = 1 << 4;

#[derive(Clone, Debug)]
pub struct WorldState {
    pub tick: u32,
    pub active_tanks: usize,
    pub team: [u8; MAX_TANKS],
    pub class: [TankClass; MAX_TANKS],
    pub alive: [bool; MAX_TANKS],
    pub disabled: [bool; MAX_TANKS],
    pub x_mm: [i32; MAX_TANKS],
    pub y_mm: [i32; MAX_TANKS],
    pub rem_x: [i16; MAX_TANKS],
    pub rem_y: [i16; MAX_TANKS],
    pub speed_mm_s: [i32; MAX_TANKS],
    pub hull_brads: [u16; MAX_TANKS],
    pub turret_brads: [u16; MAX_TANKS],
    pub hull_turn_rem: [i16; MAX_TANKS],
    pub turret_turn_rem: [i16; MAX_TANKS],
    pub hp: [i32; MAX_TANKS],
    pub ammo: [u16; MAX_TANKS],
    pub reload_ticks: [u16; MAX_TANKS],
    // War Thunder No-HP Crew + Module + Auto-FPE Damage Model (zero-GC SoA)
    pub crew_mask: [u8; MAX_TANKS],
    pub fpe_charges: [u8; MAX_TANKS],
    pub swap_move_lock_ticks: [u16; MAX_TANKS],
    pub swap_gun_lock_ticks: [u16; MAX_TANKS],
    pub engine_lock_ticks: [u16; MAX_TANKS],
    pub breech_lock_ticks: [u16; MAX_TANKS],
    pub fire_ticks: [u16; MAX_TANKS],
    pub burnout_ticks: [u16; MAX_TANKS],
    pub idle_ticks: [u16; MAX_TANKS],
    pub idle_anchor_x_mm: [i32; MAX_TANKS],
    pub idle_anchor_y_mm: [i32; MAX_TANKS],
    pub stuck_ticks: [u16; MAX_TANKS],
    pub fired_this_tick: [bool; MAX_TANKS],
    pub last_fired_tick: [u32; MAX_TANKS],
    pub last_combat_tick: u32,
    // Per-team fog-of-war detection & last-known enemy memory (zero omniscient leak)
    pub enemy_visible: [[bool; MAX_TANKS]; 2],
    pub enemy_known: [[bool; MAX_TANKS]; 2],
    pub enemy_last_x_mm: [[i32; MAX_TANKS]; 2],
    pub enemy_last_y_mm: [[i32; MAX_TANKS]; 2],
    pub enemy_memory_age: [[u16; MAX_TANKS]; 2],
    pub enemy_last_alive: [[bool; MAX_TANKS]; 2],
    pub enemy_last_disabled: [[bool; MAX_TANKS]; 2],
    pub projectiles: [Projectile; MAX_PROJECTILES],
    pub events: EventRing,
    pub los: LosCache,
    pub rng: RngStreams,
}

impl WorldState {
    pub fn new(seed: u64) -> Self {
        Self {
            tick: 0,
            active_tanks: 0,
            team: [0; MAX_TANKS],
            class: [TankClass::Medium; MAX_TANKS],
            alive: [false; MAX_TANKS],
            disabled: [false; MAX_TANKS],
            x_mm: [0; MAX_TANKS],
            y_mm: [0; MAX_TANKS],
            rem_x: [0; MAX_TANKS],
            rem_y: [0; MAX_TANKS],
            speed_mm_s: [0; MAX_TANKS],
            hull_brads: [0; MAX_TANKS],
            turret_brads: [0; MAX_TANKS],
            hull_turn_rem: [0; MAX_TANKS],
            turret_turn_rem: [0; MAX_TANKS],
            hp: [0; MAX_TANKS],
            ammo: [0; MAX_TANKS],
            reload_ticks: [0; MAX_TANKS],
            crew_mask: [0; MAX_TANKS],
            fpe_charges: [1; MAX_TANKS],
            swap_move_lock_ticks: [0; MAX_TANKS],
            swap_gun_lock_ticks: [0; MAX_TANKS],
            engine_lock_ticks: [0; MAX_TANKS],
            breech_lock_ticks: [0; MAX_TANKS],
            fire_ticks: [0; MAX_TANKS],
            burnout_ticks: [0; MAX_TANKS],
            idle_ticks: [0; MAX_TANKS],
            idle_anchor_x_mm: [0; MAX_TANKS],
            idle_anchor_y_mm: [0; MAX_TANKS],
            stuck_ticks: [0; MAX_TANKS],
            fired_this_tick: [false; MAX_TANKS],
            last_fired_tick: [0; MAX_TANKS],
            last_combat_tick: 0,
            enemy_visible: [[false; MAX_TANKS]; 2],
            enemy_known: [[false; MAX_TANKS]; 2],
            enemy_last_x_mm: [[0; MAX_TANKS]; 2],
            enemy_last_y_mm: [[0; MAX_TANKS]; 2],
            enemy_memory_age: [[0; MAX_TANKS]; 2],
            enemy_last_alive: [[true; MAX_TANKS]; 2],
            enemy_last_disabled: [[false; MAX_TANKS]; 2],
            projectiles: [Projectile::default(); MAX_PROJECTILES],
            events: EventRing::default(),
            los: LosCache::default(),
            rng: RngStreams::from_match_seed(seed),
        }
    }

    pub fn spawn_tank(
        &mut self,
        team: u8,
        class: TankClass,
        x_mm: i32,
        y_mm: i32,
        heading_brads: u16,
    ) -> usize {
        let id = self.active_tanks;
        assert!(id < MAX_TANKS);
        let spec = spec_for(class);
        self.team[id] = team;
        self.class[id] = class;
        self.alive[id] = true;
        self.disabled[id] = false;
        self.x_mm[id] = x_mm;
        self.y_mm[id] = y_mm;
        self.rem_x[id] = 0;
        self.rem_y[id] = 0;
        self.speed_mm_s[id] = 0;
        self.hull_brads[id] = heading_brads;
        self.turret_brads[id] = heading_brads;
        self.hull_turn_rem[id] = 0;
        self.turret_turn_rem[id] = 0;
        self.hp[id] = spec.crew_max as i32;
        self.ammo[id] = spec.ammo_max;
        self.reload_ticks[id] = 0;
        self.crew_mask[id] = match spec.crew_max {
            5 => BIT_DRIVER | BIT_GUNNER | BIT_LOADER | BIT_CMDR | BIT_BOW,
            4 => BIT_DRIVER | BIT_GUNNER | BIT_LOADER | BIT_CMDR,
            _ => BIT_DRIVER | BIT_GUNNER | BIT_CMDR,
        };
        self.fpe_charges[id] = 1;
        self.swap_move_lock_ticks[id] = 0;
        self.swap_gun_lock_ticks[id] = 0;
        self.engine_lock_ticks[id] = 0;
        self.breech_lock_ticks[id] = 0;
        self.fire_ticks[id] = 0;
        self.burnout_ticks[id] = 0;
        self.idle_ticks[id] = 0;
        self.idle_anchor_x_mm[id] = x_mm;
        self.idle_anchor_y_mm[id] = y_mm;
        self.stuck_ticks[id] = 0;
        self.fired_this_tick[id] = false;
        self.last_fired_tick[id] = 0;
        for t in 0..2 {
            self.enemy_last_alive[t][id] = true;
            self.enemy_last_disabled[t][id] = false;
        }
        self.active_tanks += 1;
        id
    }

    #[inline]
    pub fn crew_alive(&self, id: usize) -> u8 {
        self.crew_mask[id].count_ones() as u8
    }

    /// GUARD_A: On Light/Arty (crew_max == 3), Commander doubles as Loader.
    #[inline]
    pub fn loader_ko(&self, id: usize) -> bool {
        let spec = spec_for(self.class[id]);
        let mask = self.crew_mask[id];
        (spec.crew_max >= 4 && (mask & BIT_LOADER) == 0)
            || (spec.crew_max == 3 && (mask & BIT_CMDR) == 0)
    }

    #[inline]
    pub fn cmdr_ko(&self, id: usize) -> bool {
        (self.crew_mask[id] & BIT_CMDR) == 0
    }

    #[inline]
    pub fn track_disabled(&self, id: usize) -> bool {
        self.engine_lock_ticks[id] > 0
            || self.swap_move_lock_ticks[id] > 0
            || self.fire_ticks[id] > 0
            || self.burnout_ticks[id] > 0
    }

    #[inline]
    pub fn gun_disabled(&self, id: usize) -> bool {
        self.breech_lock_ticks[id] > 0
            || self.swap_gun_lock_ticks[id] > 0
            || self.fire_ticks[id] > 0
            || self.burnout_ticks[id] > 0
    }

    /// Canonical FNV-1a 64-bit state hash across all authoritative state & RNG streams.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u32(self.tick);
        h.write_u32(self.last_combat_tick);
        h.write_u32(self.active_tanks as u32);
        for i in 0..self.active_tanks {
            h.write_u8(self.team[i]);
            h.write_u8(self.class[i] as u8);
            h.write_u8(self.alive[i] as u8);
            h.write_u8(self.disabled[i] as u8);
            h.write_i32(self.x_mm[i]);
            h.write_i32(self.y_mm[i]);
            h.write_i16(self.rem_x[i]);
            h.write_i16(self.rem_y[i]);
            h.write_i32(self.speed_mm_s[i]);
            h.write_u16(self.hull_brads[i]);
            h.write_u16(self.turret_brads[i]);
            h.write_i16(self.hull_turn_rem[i]);
            h.write_i16(self.turret_turn_rem[i]);
            h.write_i32(self.hp[i]);
            h.write_u16(self.ammo[i]);
            h.write_u16(self.reload_ticks[i]);
            h.write_u8(self.crew_mask[i]);
            h.write_u8(self.fpe_charges[i]);
            h.write_u16(self.swap_move_lock_ticks[i]);
            h.write_u16(self.swap_gun_lock_ticks[i]);
            h.write_u16(self.engine_lock_ticks[i]);
            h.write_u16(self.breech_lock_ticks[i]);
            h.write_u16(self.fire_ticks[i]);
            h.write_u16(self.burnout_ticks[i]);
            h.write_u16(self.idle_ticks[i]);
            h.write_i32(self.idle_anchor_x_mm[i]);
            h.write_i32(self.idle_anchor_y_mm[i]);
            h.write_u16(self.stuck_ticks[i]);
            h.write_u8(self.fired_this_tick[i] as u8);
            h.write_u32(self.last_fired_tick[i]);
            for t in 0..2 {
                h.write_u8(self.enemy_visible[t][i] as u8);
                h.write_u8(self.enemy_known[t][i] as u8);
                h.write_i32(self.enemy_last_x_mm[t][i]);
                h.write_i32(self.enemy_last_y_mm[t][i]);
                h.write_u16(self.enemy_memory_age[t][i]);
                h.write_u8(self.enemy_last_alive[t][i] as u8);
                h.write_u8(self.enemy_last_disabled[t][i] as u8);
            }
        }
        for p in &self.projectiles {
            h.write_u8(p.active as u8);
            if p.active {
                h.write_u8(p.owner_id);
                h.write_u8(p.team);
                h.write_u8(p.class as u8);
                h.write_i64(p.x_um);
                h.write_i64(p.y_um);
                h.write_i64(p.rem_x);
                h.write_i64(p.rem_y);
                h.write_i64(p.vx_um_s);
                h.write_i64(p.vy_um_s);
                h.write_i32(p.origin_x_mm);
                h.write_i32(p.origin_y_mm);
                h.write_u16(p.heading_brads);
                h.write_u16(p.ticks_alive);
            }
        }
        self.rng.hash_into(&mut h);
        h.finish()
    }
}
