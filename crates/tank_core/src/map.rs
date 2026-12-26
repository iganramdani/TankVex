//! Deterministic Map v1 JSON loader, 200x200 terrain grid, and M1 map validator.

use serde::Deserialize;
use std::collections::VecDeque;

pub const MAP_WIDTH_MM: i32 = 1_000_000;
pub const MAP_HEIGHT_MM: i32 = 1_000_000;
pub const CELL_SIZE_MM: i32 = 5_000;
pub const GRID_W: usize = 200;
pub const GRID_H: usize = 200;

pub const CELL_BLOCKER: u8 = 1 << 0;
pub const CELL_COVER: u8 = 1 << 1;
pub const CELL_FOREST: u8 = 1 << 2;
pub const CELL_RIDGE: u8 = 1 << 3;

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct SpawnSpec {
    pub team: u8,
    pub slot: u8,
    pub x_mm: i32,
    pub y_mm: i32,
    pub heading_brads: u16,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct RectZone {
    pub x_mm: i32,
    pub y_mm: i32,
    pub w_mm: i32,
    pub h_mm: i32,
    pub kind: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MapJson {
    pub map_id: String,
    pub map_version: u32,
    pub width_mm: i32,
    pub height_mm: i32,
    pub cell_size_mm: i32,
    pub grid_w: usize,
    pub grid_h: usize,
    pub symmetry: String,
    pub spawns: Vec<SpawnSpec>,
    pub obstacles: Vec<RectZone>,
    pub cover: Vec<RectZone>,
    pub forest: Vec<RectZone>,
    pub ridge: Vec<RectZone>,
    pub content_hash: String,
}

#[derive(Clone, Debug)]
pub struct MapGrid {
    pub map_id: String,
    pub map_version: u32,
    pub cells: Vec<u8>, // Fixed 200*200 = 40,000 bytes after init
    pub spawns: Vec<SpawnSpec>,
}

impl MapGrid {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let parsed: MapJson = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        Self::validate_and_build(&parsed)
    }

    pub fn validate_and_build(m: &MapJson) -> Result<Self, String> {
        if m.width_mm != MAP_WIDTH_MM || m.height_mm != MAP_HEIGHT_MM {
            return Err("Map dimensions must be 1000000x1000000 mm".into());
        }
        if m.cell_size_mm != CELL_SIZE_MM || m.grid_w != GRID_W || m.grid_h != GRID_H {
            return Err("Grid must be 200x200 at 5000 mm/cell".into());
        }
        if m.symmetry != "rot180" {
            return Err("Map symmetry must be rot180".into());
        }

        // Verify rot180 symmetry for all zones
        for list in [&m.obstacles, &m.cover, &m.forest, &m.ridge] {
            for r in list {
                let rx = MAP_WIDTH_MM - (r.x_mm + r.w_mm);
                let ry = MAP_HEIGHT_MM - (r.y_mm + r.h_mm);
                let found = list.iter().any(|o| {
                    o.x_mm == rx
                        && o.y_mm == ry
                        && o.w_mm == r.w_mm
                        && o.h_mm == r.h_mm
                        && o.kind == r.kind
                });
                if !found {
                    return Err(format!("rot180 symmetry violation on zone {}", r.kind));
                }
            }
        }

        let mut cells = vec![0u8; GRID_W * GRID_H];
        let mut stamp = |zones: &[RectZone], flag: u8| {
            for z in zones {
                let gx0 = (z.x_mm / CELL_SIZE_MM).clamp(0, GRID_W as i32) as usize;
                let gy0 = (z.y_mm / CELL_SIZE_MM).clamp(0, GRID_H as i32) as usize;
                let gx1 = ((z.x_mm + z.w_mm + CELL_SIZE_MM - 1) / CELL_SIZE_MM)
                    .clamp(0, GRID_W as i32) as usize;
                let gy1 = ((z.y_mm + z.h_mm + CELL_SIZE_MM - 1) / CELL_SIZE_MM)
                    .clamp(0, GRID_H as i32) as usize;
                for gy in gy0..gy1 {
                    for gx in gx0..gx1 {
                        cells[gy * GRID_W + gx] |= flag;
                    }
                }
            }
        };
        stamp(&m.obstacles, CELL_BLOCKER);
        stamp(&m.cover, CELL_COVER);
        stamp(&m.forest, CELL_FOREST);
        stamp(&m.ridge, CELL_RIDGE);

        let grid = Self {
            map_id: m.map_id.clone(),
            map_version: m.map_version,
            cells,
            spawns: m.spawns.clone(),
        };

        // Check spawn LOS blocked and >= 10m (2x2 cell) nav connectivity
        let t0: Vec<&SpawnSpec> = m.spawns.iter().filter(|s| s.team == 0).collect();
        let t1: Vec<&SpawnSpec> = m.spawns.iter().filter(|s| s.team == 1).collect();
        if t0.is_empty() || t0.len() != t1.len() {
            return Err("Teams must have equal non-empty spawns".into());
        }
        for a in &t0 {
            for b in &t1 {
                if grid.has_clear_los_mm(a.x_mm, a.y_mm, b.x_mm, b.y_mm) {
                    return Err("Opposing spawns must not have clear LOS".into());
                }
            }
        }
        if !grid.connected_10m_corridor(t0[0].x_mm, t0[0].y_mm, t1[0].x_mm, t1[0].y_mm) {
            return Err("Spawns are not connected by >= 10m corridor".into());
        }

        Ok(grid)
    }

    #[inline]
    pub fn cell_flags(&self, gx: usize, gy: usize) -> u8 {
        self.cells[gy * GRID_W + gx]
    }

    #[inline]
    pub fn is_blocked_cell(&self, gx: usize, gy: usize) -> bool {
        (self.cell_flags(gx, gy) & CELL_BLOCKER) != 0
    }

    /// Deterministic integer raycast LOS check across 5 m cells.
    pub fn has_clear_los_mm(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        let steps = 400i64;
        for i in 0..=steps {
            let x = (x0 as i64) + ((x1 as i64 - x0 as i64) * i) / steps;
            let y = (y0 as i64) + ((y1 as i64 - y0 as i64) * i) / steps;
            let gx = (x / CELL_SIZE_MM as i64).clamp(0, (GRID_W - 1) as i64) as usize;
            let gy = (y / CELL_SIZE_MM as i64).clamp(0, (GRID_H - 1) as i64) as usize;
            if self.is_blocked_cell(gx, gy) {
                return false;
            }
        }
        true
    }

    pub fn connected_10m_corridor(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        let passable_2x2 = |gx: usize, gy: usize| -> bool {
            gx + 1 < GRID_W
                && gy + 1 < GRID_H
                && !self.is_blocked_cell(gx, gy)
                && !self.is_blocked_cell(gx + 1, gy)
                && !self.is_blocked_cell(gx, gy + 1)
                && !self.is_blocked_cell(gx + 1, gy + 1)
        };
        let sx = (x0 / CELL_SIZE_MM).clamp(0, (GRID_W - 2) as i32) as usize;
        let sy = (y0 / CELL_SIZE_MM).clamp(0, (GRID_H - 2) as i32) as usize;
        let tx = (x1 / CELL_SIZE_MM).clamp(0, (GRID_W - 2) as i32) as usize;
        let ty = (y1 / CELL_SIZE_MM).clamp(0, (GRID_H - 2) as i32) as usize;
        if !passable_2x2(sx, sy) || !passable_2x2(tx, ty) {
            return false;
        }
        let mut visited = vec![false; GRID_W * GRID_H];
        let mut q = VecDeque::new();
        visited[sy * GRID_W + sx] = true;
        q.push_back((sx, sy));
        while let Some((cx, cy)) = q.pop_front() {
            if cx == tx && cy == ty {
                return true;
            }
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && ny >= 0 {
                    let (ux, uy) = (nx as usize, ny as usize);
                    if ux + 1 < GRID_W
                        && uy + 1 < GRID_H
                        && !visited[uy * GRID_W + ux]
                        && passable_2x2(ux, uy)
                    {
                        visited[uy * GRID_W + ux] = true;
                        q.push_back((ux, uy));
                    }
                }
            }
        }
        false
    }

    /// Deterministic integer swept-segment vs terrain blocker raycast.
    /// Returns earliest Q15 hit fraction along (x0,y0)->(x1,y1) in [0..=32768], or None if clear.
    pub fn swept_segment_first_blocker_t_q15(
        &self,
        x0: i64,
        y0: i64,
        x1: i64,
        y1: i64,
    ) -> Option<i64> {
        let max_delta = (x1 - x0).abs().max((y1 - y0).abs());
        let steps = (max_delta / 1_000).max(1);
        for i in 0..=steps {
            let x = x0 + ((x1 - x0) * i) / steps;
            let y = y0 + ((y1 - y0) * i) / steps;
            if x < 0 || x >= MAP_WIDTH_MM as i64 || y < 0 || y >= MAP_HEIGHT_MM as i64 {
                return Some((i * 32_768) / steps);
            }
            let gx = (x / CELL_SIZE_MM as i64).clamp(0, (GRID_W - 1) as i64) as usize;
            let gy = (y / CELL_SIZE_MM as i64).clamp(0, (GRID_H - 1) as i64) as usize;
            if self.is_blocked_cell(gx, gy) {
                return Some((i * 32_768) / steps);
            }
        }
        None
    }

    /// Shared deterministic spawn helper reading `self.spawns` (sorted by slot) for both teams.
    pub fn spawn_teams<F>(
        &self,
        state: &mut crate::state::WorldState,
        n_per_team: usize,
        mut class_for: F,
    ) where
        F: FnMut(usize) -> crate::class_table::TankClass,
    {
        let mut t0: Vec<&SpawnSpec> = self.spawns.iter().filter(|s| s.team == 0).collect();
        let mut t1: Vec<&SpawnSpec> = self.spawns.iter().filter(|s| s.team == 1).collect();
        t0.sort_by_key(|s| s.slot);
        t1.sort_by_key(|s| s.slot);
        for i in 0..n_per_team {
            let cls = class_for(i);
            let s0 = t0[i % t0.len()];
            let s1 = t1[i % t1.len()];
            state.spawn_tank(0, cls, s0.x_mm, s0.y_mm, s0.heading_brads);
            state.spawn_tank(1, cls, s1.x_mm, s1.y_mm, s1.heading_brads);
        }
    }
}
