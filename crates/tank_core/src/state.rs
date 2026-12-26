//! Zero-GC fixed-capacity SoA WorldState (20 tanks, 64 projectiles, 128 events).

use crate::class_table::{spec_for, TankClass};
use crate::event::EventRing;
use crate::fixed::Fnv1a64;
use crate::los::LosCache;
use crate::projectile::Projectile;
use crate::rng::RngStreams;

pub const MAX_TANKS: usize = 20;
pub const MAX_PROJECTILES: usize = 64;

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
    pub track_hp: [i32; MAX_TANKS],
    pub gun_hp: [i32; MAX_TANKS],
    pub idle_ticks: [u16; MAX_TANKS],
    pub idle_anchor_x_mm: [i32; MAX_TANKS],
    pub idle_anchor_y_mm: [i32; MAX_TANKS],
    pub stuck_ticks: [u16; MAX_TANKS],
    pub fired_this_tick: [bool; MAX_TANKS],
    pub last_fired_tick: [u32; MAX_TANKS],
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
            track_hp: [200; MAX_TANKS],
            gun_hp: [200; MAX_TANKS],
            idle_ticks: [0; MAX_TANKS],
            idle_anchor_x_mm: [0; MAX_TANKS],
            idle_anchor_y_mm: [0; MAX_TANKS],
            stuck_ticks: [0; MAX_TANKS],
            fired_this_tick: [false; MAX_TANKS],
            last_fired_tick: [0; MAX_TANKS],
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
        self.hp[id] = spec.hp_max;
        self.ammo[id] = spec.ammo_max;
        self.reload_ticks[id] = 0;
        self.track_hp[id] = 200;
        self.gun_hp[id] = 200;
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
    pub fn track_disabled(&self, id: usize) -> bool {
        self.track_hp[id] <= 0
    }

    #[inline]
    pub fn gun_disabled(&self, id: usize) -> bool {
        self.gun_hp[id] <= 0
    }

    /// Canonical FNV-1a 64-bit state hash across all authoritative state & RNG streams.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u32(self.tick);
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
            h.write_i32(self.track_hp[i]);
            h.write_i32(self.gun_hp[i]);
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
